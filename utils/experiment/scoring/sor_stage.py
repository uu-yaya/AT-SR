"""逐方法核对所有封存，随后才接入私有身份和评分真值。"""

import codecs
from pathlib import Path

import numpy as np

from utils.io import need, save, sha
from . import sor_receipt
from ..inputs.acceptance import compare
from ..inputs.pad import token
from ..inputs.build import fingerprint
from ..inputs.sor_stage import PURPOSE, check_source
from ..inputs import sor_joint
from ..predict import sor_extra, sor_gates as policy
from . import sor_gates, sor_legacy
from ..pad_contract import arrays, attempt, checked_ref, checked_json, key
from ..predict import sor as public, sor_stage as producer
from ..predict.handoff import _serial, only
from ..predict.sor_candidates import DirectOffsets
from ..predict import sor_sweep as sweep
from . import sor_sweep, sor_writeback
from ..inputs import sor_writeback as write_inputs
from ..predict import sor_writeback as writes
from . import sor_references, sor_quality, sor_ranking
from . import pad, sor, sor_offsets, sor_blce
from ..predict import sor_blce as evidence


def output(run, m, method, digest):
    data = arrays(run / (m["token"] + ".npz"), digest)
    compare("token", data.pop("token").item(), m["token"])
    if method in policy.METHODS:
        compare("gate scheme", data["scheme"].item(), method)
        method = "O-FB"
    compare("method", data.pop("method").item(), method)
    return data


def validate(z, alarm, data, method):
    sor_references.verify(z, alarm, data, method)
    loc = tuple(data["idx"][:, 1:].T)
    valid = data["available"]
    need(
        {"after_offsets", "observed", "occupied", "accepted", "changed"} <= data.keys(),
        "Missing Xoff evidence",
    )
    x, seen, slots, accepted, changed = (
        data.pop(k)
        for k in ("after_offsets", "observed", "occupied", "accepted", "changed")
    )
    need(
        x.shape == z["raw"].shape
        and x.dtype == np.float64
        and accepted.shape == changed.shape == alarm.shape
        and seen.dtype == slots.dtype == bool
        and np.array_equal(seen, z["observed"])
        and np.array_equal(slots, z["occupied"])
        and accepted.dtype == changed.dtype == bool
        and np.array_equal(accepted[loc], valid)
        and not accepted[~alarm].any()
        and np.array_equal(x[accepted], data["candidate_xy"][valid])
        and np.array_equal(x[~accepted], z["raw"][~accepted], equal_nan=True)
        and np.array_equal(changed, np.linalg.norm(x - z["raw"], axis=-1) > 1e-6),
        "Wrong Xoff coordinates or masks",
    )
    return DirectOffsets(data, x, seen, slots, accepted, changed)


# 8852040 仅在单独拆出 C0 时多传轮次。只读兼容这一对准备版本，
# 仍要求完整预测版本、原始写回权限和私有来源逐件通过。新预测只接受当前准备。
WRITEBACK_INPUT = "utils/experiment/inputs/sor_writeback.py"
LEGACY_INPUT = "b5346dafc667a40878c5d7ab3609a42938b2a21f5adb068563d3de2041a4b3e4"
SCOPED_INPUT = "a67c6da256e5c6c9c803ab339c666ec889fa2d1631258da0bda883f09205c268"


def writeback_version(version, rec, grouped=False):
    expected = writes.version(grouped)
    current = expected["implementation"][WRITEBACK_INPUT]
    recorded = version["implementation"][WRITEBACK_INPUT]
    if (current, recorded) == (SCOPED_INPUT, LEGACY_INPUT):
        version = dict(
            version,
            implementation={**version["implementation"], WRITEBACK_INPUT: current},
        )
    sor_legacy.check("writeback", version, expected)
    rec["writeback_input_sha256"] = recorded


def verify_version(stage, method, version, grouped, rec):
    if stage == "writeback":
        return writeback_version(version, rec, grouped)
    if stage == "sweep":
        expected = sweep.version()
    elif stage == "gate":
        expected = policy.version(method)
    elif stage == "blce":
        expected = evidence.version(grouped)
    else:
        expected = producer.version(stage)
    sor_legacy.check(stage, version, expected)


def unseal(runs, base, stage, rec):
    receipts = {}
    groups = None
    members: list[dict] = []
    methods = ("BLCE",) if stage == "blce" else producer.METHODS
    if stage in ("sweep", "writeback"):
        methods = ("O-FB",)
    if stage == "gate":
        methods = policy.METHODS
        need(len(runs) == 1, "Verify each gate seal separately")
    need(len(runs) in (1, len(methods)), "Expected one method or all three")
    for run in runs:
        need(
            run.parent == base / "runs" and run.resolve() == run,
            "Wrong preparation for SOR pair",
        )
        digest = checked_ref(base / "seals" / (run.name + ".ref"))
        seal = checked_json(run / "predictions_frozen.json", digest)
        method = seal["method"]
        if stage == "gate":
            compare("candidate method", method, "O-FB")
            method = seal["version"]["scheme"]
        need(
            method in methods and method not in receipts,
            "Duplicate or invalid method",
        )
        need(
            seal["run"] == run.name
            and seal["mode"] == "Verify"
            and seal["ok"] is True
            and seal["entry"] == "atsr-predict"
            and seal["schema"] == producer.SCHEMA
            and seal["stage"] == stage,
            "Invalid stage seal",
        )
        if groups is None:
            ticket = base / "public" / (key(seal["public"]) + ".json")
            loader = (
                sor_extra.groups
                if stage in ("blce", "writeback")
                else public.public_groups
            )
            groups, binding, reg = loader(ticket)
            producer.permission(base, stage, binding)
            if stage == "gate":
                policy.permission(base, method, binding)
            members = [dict(m, group=g["group"]) for g in groups for m in g["members"]]
        verify_version(
            stage, method, seal["version"], reg.get("schema") == sor_extra.PUBLIC, rec
        )
        if stage == "writeback":
            compare(
                "writeback permission",
                checked_ref(base / "writeback.ref"),
                fingerprint([binding, rec["writeback_input_sha256"]]),
            )
        compare("registration", seal["preparation_sha256"], binding)
        compare("PAD", seal["detector"], reg["detector"])
        compare("ticket", seal["public"], ticket.stem)
        index = checked_json(run / "predictions.json", seal["sha256"])
        compare("expected", seal["expected"], len(members))
        compare("actual", seal["actual"], len(members))
        compare(
            "inventory",
            sorted(p.name for p in run.glob("*.npz")),
            sorted(m["token"] + ".npz" for m in members),
        )
        results = {}
        for row, m in zip(index, members, strict=True):
            results[m["token"]] = key(row.pop("result"))
            compare("member", row, m)
        receipts[method] = (run, results)
        rec.setdefault("seals", {})[method] = dict(run=str(run), sha256=digest)
    need(groups is not None, "Missing stage run")
    for m in members:
        rec["current"] = m["token"]
        z, alarm = public.window(
            ticket.parent, m, reg["detector"]["parameters"]["threshold"]
        )
        for method, (run, results) in receipts.items():
            if stage == "writeback":
                with only(run / (m["token"] + ".npz")):
                    data = output(run, m, method, results[m["token"]])
                    sor_writeback.check(z, alarm, data)
                continue
            data = output(run, m, method, results[m["token"]])
            if stage == "sweep":
                sor_sweep.check(z, alarm, data)
            elif stage == "gate":
                sor_gates.check(z, alarm, data, method)
            elif stage == "blce":
                sor_blce.check(z, alarm, data)
            else:
                validate(z, alarm, data, method)
    rec.pop("current")
    return groups, reg, members, receipts


def summary_points(base, prepared, members, runs, rec):
    ref = prepared["source"]["batch"]
    path = Path(ref["path"])
    body = checked_json(path, ref["sha256"])
    roster = {token(row): row for row in body["inputs"]}
    lookup = {m["token"]: m for m in members}

    def load(m):
        k = m["token"]
        rec["current"] = k
        row = roster[k]
        z = arrays(base / "public" / (k + ".npz"), m["sha256"])
        truth = pad.truth_arrays(path.parents[2], row)
        outputs = {
            name: validate(
                z, public.full_alarm(z), output(run, m, name, results[k]), name
            )
            for name, (run, results) in runs.items()
        }
        return row, z, truth, outputs

    clips = []
    for m in members:
        row, z, truth, outputs = load(m)
        member = {
            k: row[k]
            for k in (
                "video",
                "anchor",
                "draw",
                "condition",
                "seed",
                "input_id",
                "source_id",
                "truth_id",
            )
        }
        clips.append(
            sor_offsets.clip(dict(member, token=m["token"]), z, truth, outputs)
        )
    report = sor_offsets.summary(clips)
    for panel in report.get("figure_D5", []):
        sample = panel["case"]
        if not sample:
            continue
        row, z, truth, outputs = load(lookup[sample["token"]])
        v, a, slot, j, t = sample["key"]
        p = np.flatnonzero(z["persons"] == slot).item()
        i = sample["alarm_index"]
        compare(
            "case location",
            [v, a, p, j, t],
            [
                row["video"],
                row["anchor"],
                *map(int, outputs["O0"].rows["idx"][i, [2, 3, 1]]),
            ],
        )

        def track(x, mask):
            return [
                pt.tolist() if ok else None
                for pt, ok in zip(x[:, p, j], mask[:, p, j], strict=True)
            ]

        sample.update(
            original=track(truth["reference"], truth["reference_observed"]),
            raw=track(z["raw"], z["observed"]),
            filled=track(z["temporary"], z["filled"]),
            frames=z["source_frames"].tolist(),
            methods={
                k: dict(
                    xoff=out.after_offsets[t, p, j].tolist(),
                    source=int(out.rows["source"][i]),
                    ref_frames=out.rows["ref_frames"][i].tolist(),
                    candidate=out.rows["candidate_xy"][i].tolist()
                    if out.rows["available"][i]
                    else None,
                )
                for k, out in outputs.items()
            },
        )
    rec.pop("current")
    return clips, report


def score(run: Path, private: Path, stage, pair, output_root=None, comparison=None):
    run = run.absolute()
    base = run.parents[1]
    need(
        base.parent.name == "Verify"
        and run.parent.name == "runs"
        and run.resolve() == run
        and private.absolute() == base / "private.json"
        and (base / "scores").resolve() == base / "scores",
        "Wrong SOR binding",
    )
    dest = sor_receipt.destination(run, output_root)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema=producer.SCHEMA,
            formal=False,
            stage=stage,
            implementation=sha(__file__),
            references_sha256=sha(sor_references.__file__),
            measure_sha256=sha((sor_blce if stage == "blce" else sor_offsets).__file__),
        )
        upstream = "blce" if stage == "ranking" else stage
        paths = [run, *[p.absolute() for p in pair]]
        with _serial:
            codecs.lookup("cp437")
            if stage == "writeback":
                need(len(paths) <= 3, "Expected B with optional D8 and D9")
                groups, reg, members, runs = unseal([run], base, stage, rec)
                rec["comparisons"] = []
                peers = []
                for p in paths[1:]:
                    audit: dict = {}
                    rec["comparisons"].append(audit)
                    peers.append(unseal([p], p.parents[1], "gate", audit))
            elif stage == "gate":
                need(len(paths) <= 2, "Expected one gate result or a pair")
                verified = [unseal([p], p.parents[1], stage, rec) for p in paths]
                groups, reg, members, runs = verified[0]
            else:
                groups, reg, members, runs = unseal(paths, base, upstream, rec)
        binding = (
            write_inputs
            if stage == "writeback" and reg.get("schema") == sor_extra.PUBLIC
            else sor_joint
            if reg.get("schema") == sor_extra.PUBLIC
            else sor
        )
        rec["binding_sha256"] = sha(binding.__file__)
        if binding is write_inputs:
            prepared = binding.bind(
                private.absolute(),
                groups,
                reg,
                producer_sha256=rec["writeback_input_sha256"],
            )
        else:
            prepared = binding.bind(private.absolute(), groups, reg)
        check_source(prepared["source"])
        cfg = prepared["config"]
        if stage == "writeback":
            compare("purpose", cfg["purpose"], write_inputs.PURPOSE)
            shared = sor_writeback.comparisons(prepared, groups, peers, rec)
        elif stage == "gate":
            runs = sor_gates.pair(prepared, verified, rec)
            rec["policies"] = {m: policy.rule(m) for m in runs}
        else:
            compare(
                "purpose",
                cfg["purpose"],
                "2.3A2" if upstream == "sweep" else PURPOSE[upstream],
            )
        rec.update(
            config=cfg,
            config_sha256=prepared["config_sha256"],
            source=prepared["source"],
            public=reg["public"],
            actual=len(members),
            scope=cfg["scope"],
        )
        if stage == "writeback":
            rec.update(
                measure_sha256=sha(sor_writeback.__file__),
                quality_sha256=sha(sor_quality.__file__),
                stats_sha256=sha(sor_offsets.__file__),
                gate_sha256=sha(sor_gates.__file__),
                blce_check_sha256=sha(sor_blce.__file__),
            )
            clips, report = sor_writeback.summarize(
                base, prepared, members, runs, output, rec, shared
            )
        elif stage == "sweep":
            rec.update(
                measure_sha256=sha(sor_sweep.__file__),
                quality_sha256=sha(sor_quality.__file__),
                stats_sha256=sha(sor_offsets.__file__),
                blce_check_sha256=sha(sor_blce.__file__),
            )
            clips, report = sor_sweep.summarize(
                base, prepared, members, runs, output, rec, dest
            )
        elif stage == "gate":
            rec.update(
                measure_sha256=sha(sor_gates.__file__),
                quality_sha256=sha(sor_quality.__file__),
                stats_sha256=sha(sor_offsets.__file__),
                blce_check_sha256=sha(sor_blce.__file__),
            )
            clips, report = sor_gates.summarize(
                base, prepared, members, runs, output, rec
            )
        elif stage == "ranking":
            rec.update(
                measure_sha256=sha(sor_ranking.__file__),
                quality_sha256=sha(sor_quality.__file__),
                stats_sha256=sha(sor_offsets.__file__),
                blce_check_sha256=sha(sor_blce.__file__),
            )
            clips, report = sor_ranking.summarize(
                base, prepared, members, runs, output, rec
            )
        elif stage == "blce":
            clips, report = sor_blce.summarize(prepared, members, runs, output, rec)
        else:
            clips, report = summary_points(base, prepared, members, runs, rec)
        details = dest / "clips.json"
        save(details, clips)
        path = dest / "verification.json"
        return sor_receipt.publish(
            path,
            dict(
                rec,
                ok=True,
                report=report,
                details=str(details),
                details_sha256=sha(details),
            ),
            comparison,
        )
