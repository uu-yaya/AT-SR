"""逐方法核对所有封存，随后才接入私有身份和评分真值。"""

import codecs
from pathlib import Path
from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from ..inputs.acceptance import compare
from ..inputs.pad import token
from ..inputs.sor_stage import PURPOSE
from ..pad_contract import arrays, attempt, checked_ref, checked_json, key
from ..predict import sor as public, sor_stage as producer
from ..predict.handoff import _serial
from ..predict.sor_candidates import DirectOffsets
from . import pad, sor, sor_offsets


def output(run, m, method, digest):
    data = arrays(run / (m["token"] + ".npz"), digest)
    compare("token", data.pop("token").item(), m["token"])
    compare("method", data.pop("method").item(), method)
    return data


def validate(z, alarm, data, method):
    expected_source = {"O0": (1,), "O2": (3,), "O-FB": (3, 4)}
    need(
        np.array_equal(
            data["available"], np.isin(data["source"], expected_source[method])
        )
        and np.array_equal(data["fallback_used"], data["source"] == 4)
        and not np.any((~data["available"]) & (data["source"] != 0)),
        "Wrong candidate source",
    )
    idx = data["idx"]
    need(
        idx.dtype.kind == "i"
        and idx.shape == (int(alarm.sum()), 4)
        and not idx[:, 0].any()
        and np.array_equal(idx[:, 1:], np.argwhere(alarm)),
        "Wrong alarm locations",
    )
    loc = tuple(idx[:, 1:].T)
    valid = data["available"]
    need(
        valid.dtype == bool
        and valid.shape == (len(idx),)
        and np.array_equal(data["observed_xy"], z["raw"][loc])
        and np.array_equal(data["score"], z["score"][alarm[2:18]])
        and np.array_equal(valid, np.isfinite(data["candidate_xy"]).all(1))
        and np.array_equal(valid, data["reason"] == 0),
        "Invalid sealed candidates",
    )
    x, seen, slots, accepted, changed = (
        data.pop(k)
        for k in ("after_offsets", "observed", "occupied", "accepted", "changed")
    )
    need(
        np.array_equal(seen, z["observed"])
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


def unseal(runs, base, stage, rec):
    receipts = {}
    groups = None
    members: list[dict] = []
    need(len(runs) in (1, 3), "Expected one method or all three")
    for run in runs:
        need(
            run.parent == base / "runs" and run.resolve() == run,
            "Wrong preparation for SOR pair",
        )
        digest = checked_ref(base / "seals" / (run.name + ".ref"))
        seal = checked_json(run / "predictions_frozen.json", digest)
        method = seal["method"]
        need(
            method in producer.METHODS and method not in receipts,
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
        compare("version", seal["version"], producer.version(stage))
        if groups is None:
            ticket = base / "public" / (key(seal["public"]) + ".json")
            groups, binding, reg = public.public_groups(ticket)
            producer.permission(base, stage, binding)
            members = [dict(m, group=g["group"]) for g in groups for m in g["members"]]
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
            data = output(run, m, method, results[m["token"]])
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


def score(run: Path, private: Path, stage, pair):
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
    dest = base / "scores" / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema=producer.SCHEMA,
            formal=False,
            stage=stage,
            implementation=sha(__file__),
            measure_sha256=sha(sor_offsets.__file__),
            binding_sha256=sha(sor.__file__),
        )
        with _serial:
            codecs.lookup("cp437")
            groups, reg, members, runs = unseal(
                [run, *[p.absolute() for p in pair]], base, stage, rec
            )
        prepared = sor.bind(private.absolute(), groups, reg)
        cfg = prepared["config"]
        compare("purpose", cfg["purpose"], PURPOSE[stage])
        rec.update(
            config=cfg,
            config_sha256=prepared["config_sha256"],
            source=prepared["source"],
            public=reg["public"],
            actual=len(members),
            scope=cfg["scope"],
        )
        clips, report = summary_points(base, prepared, members, runs, rec)
        details = dest / "clips.json"
        save(details, clips)
        path = dest / "verification.json"
        save(
            path,
            dict(
                rec,
                ok=True,
                report=report,
                details=str(details),
                details_sha256=sha(details),
            ),
        )
        return path
