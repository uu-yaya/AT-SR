"""V13–14。复用 V12 的只读验封结果，随后连接 P0 真值，按位置比较等量写回。"""

import codecs
from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from ..inputs import sor_topk as preparation
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import ROOT, arrays, arrays_id, attempt
from ..predict.handoff import _serial
from . import sor_topk, sor_writeback, sor_stage, sor_selection
from .sor_quality import category, evaluation


def contributions(member, info, z, truth, scales, b, topk):
    """有效候选以 B 报警行号定位，偏移贡献覆盖包括漏检在内的整个偏移集合。"""
    off = truth["offset"]
    untouched = truth["reference_observed"] & ~off & ~truth["missing"]
    need(
        np.array_equal(z["raw"][untouched], truth["reference"][untouched]),
        "Unperturbed input differs",
    )
    points = sor_writeback.positions(z, truth, scales, b)
    available = b["available"]
    loc = tuple(b["idx"][:, 1:].T)
    unperturbed = untouched[loc]
    need(
        np.all((off[loc] ^ unperturbed)[available]), "Invalid observation at candidate"
    )
    full_id = fingerprint(
        [member["token"], member["sha256"], arrays_id(sor_writeback.full_result(b))]
    )
    compare("SCG identity", full_id, member["full_id"])
    compare("PAD rank", topk["rank"].tolist(), member["ranks"])
    for d, name in ((b, "full"), (topk, "topk")):
        compare(
            name + " writes",
            np.flatnonzero(d["decision"]).tolist(),
            member[name + "_rows"],
        )
        compare(
            name + " modifications", int(d["changed"].sum()), member[name + "_changes"]
        )
        need(
            np.array_equal(d["changed"][loc], b["all_changed"][loc] & d["decision"]),
            "Changed locations differ from selected candidates",
        )
        need(
            np.array_equal(
                d["after_offsets"][off],
                np.where(
                    d["accepted"][off, None], b["all_after_offsets"][off], z["raw"][off]
                ),
            ),
            "Incorrect offset error source",
        )
    candidates = []
    for i in np.flatnonzero(available).tolist():
        _, t, p, j = map(int, b["idx"][i])
        candidates.append(
            dict(
                alarm_index=i,
                key=[int(z["persons"][p]), j, t],
                untouched=bool(unperturbed[i]),
                evidence=bool(b["has_evidence"][i]),
                score=float(z["score"][t - 2, p, j]),
                rank=int(topk["rank"][i]),
                modified=bool(b["all_changed"][t, p, j]),
                full=bool(b["decision"][i]),
                topk=bool(topk["decision"][i]),
            )
        )
    return dict(
        member,
        **info,
        untouched=int(untouched.sum()),
        candidates=candidates,
        offsets=points,
    )


def verify_points(clip, z, truth, scales, b, topk):
    """从掩码按坐标反查明细，避免等数量换位。三方案共享同一份评价行号。"""
    off = truth["offset"]
    rows = clip["candidates"]
    ids = np.flatnonzero(b["available"])
    compare("candidate rows", [v["alarm_index"] for v in rows], ids.tolist())
    for v, i in zip(rows, ids, strict=True):
        _, t, p, j = map(int, b["idx"][i])
        compare(f"candidate identity[{i}]", v["key"], [int(z["persons"][p]), j, t])
        need(
            v["score"] == float(b["score"][i])
            and v["evidence"] == b["has_evidence"][i]
            and v["rank"] == topk["rank"][i]
            and v["untouched"] != off[t, p, j]
            and v["modified"] == b["all_changed"][t, p, j]
            and v["full"] == b["accepted"][t, p, j]
            and v["topk"] == topk["accepted"][t, p, j],
            f"Wrong candidate contribution at {i}",
        )
    by_point = {tuple(q): i for i, q in enumerate(b["idx"][:, 1:].tolist())}
    ref = truth["reference"][off]
    length = scales[np.nonzero(off)[1]]
    before = np.linalg.norm(z["raw"][off] - ref, axis=1) / length
    after = np.linalg.norm(b["all_after_offsets"][off] - ref, axis=1) / length
    common = []
    for n, ((t, p, j), point) in enumerate(
        zip(np.argwhere(off).tolist(), clip["offsets"], strict=True)
    ):
        i = by_point.get((t, p, j))
        compare(f"offset identity[{n}]", point["key"], [int(z["persons"][p]), j, t])
        valid = i is not None and b["available"][i]
        gain = float(before[n] - after[n]) if valid else None
        need(
            i == point["alarm_index"]
            and point["gain"] == gain
            and point["input_error"] == before[n]
            and point["all_error"] == after[n],
            f"Wrong offset contribution at {n}",
        )
        if valid and b["has_evidence"][i]:
            point["quality"] = category(gain)
            common.append(i)
        elif valid:
            point["quality"] = "no_evidence"
        else:
            point["quality"] = "missed" if i is None else "no_candidate"
    loc = tuple(b["idx"][:, 1:].T)
    compare(
        "common selection rows",
        common,
        np.flatnonzero(b["has_evidence"] & off[loc]).tolist(),
    )
    clip["poffsel"] = common


def score(run, private, output_root=None):
    run = run.absolute()
    base = run.parents[1]
    dest = (
        base / "scores"
        if output_root is None
        else output_root.resolve() / "Verify" / "scores"
    )
    need(
        run.resolve() == run
        and run.parent.name == "runs"
        and base.parent.name == "Verify"
        and private.absolute() == base / "private.json"
        and dest.resolve() == dest
        and not dest.is_relative_to(run),
        "Wrong matched binding or score destination",
    )
    dest = dest / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec["requested_stage"] = "matched"
        with _serial:
            codecs.lookup("cp437")
            reg, upstream, groups, rounds, members = sor_topk.unseal(run, base, rec)
        rec.update(
            stage="matched",
            topk_scoring_sha256=rec["scoring_sha256"],
            scoring_sha256=sha(__file__),
            anatomy_sha256=sha(ROOT / "utils/readers/anatomy.py"),
            schema="atsr.sor.matched.v1",
            scoring_version={
                p: sha(ROOT / "utils" / "experiment" / "scoring" / (p + ".py"))
                for p in (
                    "sor_topk",
                    "sor_matched",
                    "sor_expectation",
                    "sor_selection",
                    "sor_quality",
                    "sor_offsets",
                    "pad",
                )
            },
        )
        prepared = preparation.bind(
            private.absolute(), reg, upstream, groups, rec["writeback"]
        )
        origin, index = upstream[3]["O-FB"]
        clips = []
        for m, info, z, truth, scales in evaluation(
            origin.parents[1], prepared, members, rec
        ):
            token = m["token"]
            compare("B prediction", m["result"], index[token])
            b = sor_stage.output(origin, m, "O-FB", index[token])
            topk = arrays(run / (token + ".npz"), m["topk"])
            rec["group"] = m["group"]
            clip = contributions(m, info, z, truth, scales, b, topk)
            verify_points(clip, z, truth, scales, b, topk)
            clips.append(clip)
        rec.pop("group", None)
        compare("scored members", len(clips), rec["expected"])
        src = prepared["source"]
        ordered = [dict(rounds[g["group"]], **g) for g in src["groups"]]
        report = sor_selection.report(ordered, clips)
        detail = dest / "clips.json"
        save(detail, clips)
        path = dest / "verification.json"
        save(
            path,
            dict(
                rec,
                ok=True,
                actual=len(clips),
                config=prepared["config"],
                config_sha256=prepared["config_sha256"],
                source=src,
                scope=prepared["config"]["scope"],
                details=str(detail),
                details_sha256=sha(detail),
                report=report,
            ),
        )
        return path
