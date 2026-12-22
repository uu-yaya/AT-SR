"""在受控端以 P0 规则生成合成模板，登记可独立回放的稀疏依据。"""

from types import SimpleNamespace
from uuid import uuid4
import json
import numpy as np

from utils.io import need, save, sha
from utils.readers.anatomy import COCO
from .. import recognition_contract as rc, recognition_table as spec
from ..mpgcn_verify import version
from ..pad_contract import ROOT
from ..predict import mpgcn_direct as direct
from . import direction_records, manifests, offset_inputs, selection
from .population import offset_plan
from .recognition_windows import admission
from .build import fingerprint as fp


def generator():
    return fp(
        version(
            spec.PROFILE,
            "utils/readers/anatomy.py",
            *(
                f"utils/experiment/inputs/{name}.py"
                for name in (
                    "recognition_windows",
                    "recognition_cases",
                    "streams",
                    "manifests",
                    "missing",
                    "selection",
                    "population",
                    "offset",
                    "directions",
                    "direction_records",
                    "offset_inputs",
                )
            ),
        )
    )


def weights(path):
    path = (
        ROOT / "config/volleyball/recognition-59a-weights.json"
        if path is None
        else path.absolute()
    )
    need(path.resolve() == path, "Unexpected synthetic weight location")
    value = json.loads(path.read_bytes())
    selection.check_weights(value, len(COCO))
    return value


def template(kind):
    x = direct.fixture()
    xy = x["xy"]
    xy[:, [1, 2, 3, 4, 5, 6, 8, 9, 10, 11]] = 0
    xy[9, 0, 1] = [101, 219]
    if kind == "linear":
        xy[10, 7, 10, 0] -= 1900
    elif kind == "gap":
        xy[:, 0, 10] = 0
    elif kind == "empty":
        xy[:] = 0
    else:
        need(kind == "spike", "Invalid synthetic template")
    obs = (xy != 0).any(-1)
    # 保留非零占位，只有显式观测能参与特征与抽样。
    obs[5, 7, 9] = False
    x.update(
        anchor=np.asarray(100),
        ball=x["ball"].astype(float),
        observed=obs,
        occupied=obs.any((0, 2)),
    )
    return x


def clip(x):
    return SimpleNamespace(
        **{
            k: x[k] for k in ("xy", "observed", "occupied", "frames", "persons", "ball")
        },
        anchor=int(x["anchor"]),
        name="synthetic",
        joint_types=None,
    )


def base(proto, i, source, draw):
    return dict(
        protocol=proto["protocol"],
        data=spec.SCHEMA,
        synthetic=True,
        video=i,
        split=rc.SPLIT,
        anchor=100,
        source_id=source,
        draw=draw,
        seed=None if draw is None else proto["seeds"][draw - 1],
    )


def screens(raw, b, needed, records):
    masks = {}
    for name in manifests.SCREENING:
        if needed.intersection(manifests.OFFSETS) or any(
            manifests.MASKS.get(c) == name for c in needed
        ):
            key = {k: v for k, v in b.items() if k != "seed"}
            record, mask = manifests.manifest(raw, dict(key, purpose=name), b["seed"])
            masks[name] = record["miss_id"], mask
            records["miss_id"][record["miss_id"]] = record
    return masks


def sampling(raw, pop, b, group, masks, weight, records):
    w = None if weight is None else selection.check_weights(weight, len(COCO))
    key = dict(b, purpose=group + "-points")
    ids, mask = zip(*masks.values(), strict=True)
    result = selection.select(
        pop["E"], mask, offset_plan(pop["H"], pop["E"]), key, b["seed"], w
    )
    need(
        result["state"] in ("selected", "skipped"),
        f"Sampling failed {group} {b['draw']}",
    )
    rec = dict(
        **key, screening=list(ids), eligible=manifests.content(pop["E"]), **result
    )
    if w is not None:
        rec.update(weights=w.tolist(), weight_sha256=fp(weight))
    rec["off_id"] = fp(rec)
    records["off_id"][rec["off_id"]] = rec
    args = dict(b, group=group, purpose=group + "-directions", off_id=rec["off_id"])
    dirs = direction_records.create(raw, rec, args, pop["scale"])
    need(not dirs["failed"], "Protected direction generation failed")
    records["direction_id"][dirs["direction_id"]] = dirs
    return dirs


def generate(cs, fixture_weights=None):
    proto = spec.profile()
    samples: dict = {}
    groups: dict = {w: [] for w in spec.scope(cs)}
    records: dict = {k: {} for k in ("miss_id", "off_id", "direction_id")}
    binding = dict(conditions=cs, protocol=proto, records=records, windows=groups)
    if spec.WEIGHTED.intersection(cs):
        binding["weights"] = weights(fixture_weights)
    else:
        need(fixture_weights is None, "Unweighted run does not accept weights")
    for i, kind in enumerate(proto["templates"]):
        x = template(kind)
        src = spec.observable(x)
        raw = clip(x)
        pop = selection.selection_population(raw, COCO)
        for draw in [None, *rc.config()["draws"]]:
            b = base(proto, i, src, draw)
            needed = ["C0"] if draw is None else [c for c in cs if c != "C0"]
            masks = screens(raw, b, set(needed), records)
            directions = {}
            for c in needed:
                miss_id, mask = masks.get(
                    manifests.MASKS.get(c), (None, np.zeros_like(raw.observed))
                )
                row = dict(b, condition=c, miss_id=miss_id)
                truth = dict(
                    reference=raw.xy,
                    reference_observed=raw.observed,
                    missing=mask,
                    offset=np.zeros_like(mask),
                )
                if c in manifests.OFFSETS:
                    group = "uniform" if c == "C13" else "weighted"
                    if group not in directions:
                        weight = None if group == "uniform" else binding["weights"]
                        directions[group] = sampling(
                            raw, pop, b, group, masks, weight, records
                        )
                    dirs = directions[group]
                    if group == "weighted":
                        row["weight_sha256"] = fp(binding["weights"])
                    multiplier = offset_inputs.AMPLITUDES[c]
                    row.update(
                        multiplier=multiplier,
                        screening=[pair[0] for pair in masks.values()],
                        off_id=dirs["off_id"],
                        direction_id=dirs["direction_id"],
                    )
                    result = offset_inputs.materialize(raw, mask, multiplier, dirs)
                    xy = result.xy
                    truth.update(offset=result.offset, direction=result.direction)
                else:
                    xy = raw.xy.copy()
                    xy[mask] = 0
                sample = dict(x, xy=xy, observed=raw.observed & ~mask)
                sid = spec.observable(sample)
                samples[sid] = sample
                obs = {
                    k: v
                    for k, v in sample.items()
                    if k not in ("joints", "ball_frames")
                }
                row.update(
                    sample=sid,
                    observable_id=spec.identity(obs),
                    truth_id=spec.identity(truth),
                )
                groups[spec.window_name(c, draw)].append(row)
    return samples, binding


def prepare(
    source,
    *,
    admission_sha256,
    identity,
    identity_sha256,
    condition,
    fixture_weights,
    variant="base",
    out,
):
    from ..predict.recognition_blind import initialize, state
    from ..scoring.recognition_pairing import audit

    admission(source, admission_sha256, identity, identity_sha256)
    need(variant in ("base", "labels"), "Invalid synthetic binding")
    cs = spec.conditions(condition)
    samples, binding = generate(cs, fixture_weights)
    proof = audit(samples, binding)
    binding.update(
        members=[
            dict(
                token=token,
                key=m,
                label=(i * 5 + i // 11 + int(variant == "labels")) % len(rc.CLASSES),
            )
            for i, (token, m) in enumerate(
                zip(spec.members(), rc.roster(), strict=True)
            )
        ][::-1],
        nonce=uuid4().hex,
        proof=fp(proof),
    )
    out.chmod(0o700)
    public = out / "public"
    public.mkdir()
    ticket = public / "ticket.json"
    jobs = spec.table_jobs(cs, binding["windows"])
    hashes = {
        sid: spec.store(public / (sid + ".npz"), data) for sid, data in samples.items()
    }
    save(
        ticket,
        dict(
            schema=spec.SCHEMA,
            mode="synthetic-Verify",
            **spec.schedule(),
            model=state(initialize()),
            jobs=jobs,
            windows=hashes,
        ),
    )
    private = out / "binding.json"
    save(private, dict(binding, ticket_sha256=sha(ticket)))
    grant = out / "grant.json"
    save(
        grant,
        dict(
            schema=spec.SCHEMA,
            admission_sha256=admission_sha256,
            ticket_sha256=sha(ticket),
            binding_sha256=sha(private),
            generator=generator(),
        ),
    )
    return dict(
        grant=str(grant),
        grant_sha256=sha(grant),
        ticket=str(ticket),
        binding=str(private),
        binding_sha256=sha(private),
        conditions=cs,
        templates=len(samples),
        pieces=len(jobs),
        members=len(jobs) * len(spec.members()),
        pairs=proof["pairs"],
        template_pairs=proof["template_pairs"],
        formal_eligible=False,
    )
