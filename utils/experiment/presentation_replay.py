"""六组离线重放。一次运行一份来源清单，逐项验证已有登记和实际输出。"""

import argparse
from collections import Counter
import os
from pathlib import Path
from uuid import uuid4

from utils.io import need, now, read, save, sha
from . import presentation as engine
from .inputs.build import fingerprint as fp
from .pad_contract import key
from .scoring.presentation_archive import document
from .presentation_replay_guard import guarded

CODE = {
    "presentation_replay",
    "presentation_replay_guard",
    "presentation_replay_checks",
} | engine.ENTRY
OMITTED = {
    "repair-predictions": "omitted-no-eligible-clips",
    "missing-examples": "no_eligible_examples",
    "detection-examples": "no_case",
    "interpolation-examples": "no_case",
}
FORMAL_PENDING = [
    "真实案例与正式批次",
    "正式识别、计时及独立复算",
    "正式图表、论文入稿与纸质核验",
    "#26 剩余验收",
]
RUNTIME_ERRORS = (
    ValueError,
    TypeError,
    OSError,
    KeyError,
    IndexError,
    AttributeError,
    ImportError,
    RuntimeError,
    OverflowError,
    AssertionError,
)


def inventory(entries):
    groups = Counter(row["group"] for row in entries.values())
    kinds = Counter(row["kind"] for row in entries.values())
    need(
        groups == dict(A=3, B=4, C=7, D=12, E=4, F=7) and kinds == {"图": 17, "表": 20},
        "P7 基线登记不完整",
    )
    return dict(groups=dict(groups), kinds=dict(kinds), sha256=fp(entries))


def manifest(path, digest, root, entries):
    records = document(path, digest)
    need(type(records) is dict, "重放来源清单须按稳定标识登记")
    missing = entries.keys() - records.keys()
    extra = records.keys() - entries.keys()
    need(not missing and not extra, f"清单与登记不同，缺失 {sorted(missing)}，额外 {sorted(extra)}")
    jobs = {}
    for uid, record in records.items():
        need(
            type(record) is dict
            and {"receipt", "receipt_sha256"}
            <= record.keys()
            <= {"receipt", "receipt_sha256", "seal", "binding"},
            f"{uid} 来源字段错误",
        )
        job = dict(receipt_sha256=key(record["receipt_sha256"]))
        for name, value in record.items():
            if name == "receipt_sha256":
                continue
            need(type(value) is str and value.strip(), f"{uid}/{name} 缺路径")
            rel = Path(value)
            need(rel.is_absolute() or ".." not in rel.parts, f"{uid}/{name} 相对路径越界")
            location = rel if rel.is_absolute() else path.parent / rel
            need(
                not root.is_relative_to(location.resolve().parent), f"{uid} 输出目录与来源目录重叠"
            )
            job[name] = location
        jobs[uid] = job
    return jobs


def examples(uid, data):
    if uid == "missing-examples":
        need(set(data) == {"19a", "19b"}, "图 19 缺子图核验")
        for name, d in data.items():
            reason = "no_two_boundaries" if name == "19a" else "no_evaluable_component"
            need(
                [r["draw"] for r in d["rounds"]] == [1, 2, 3]
                and d["reason"] == (None if d["selected"] is not None else reason),
                name + " 缺轮或省略证据错误",
            )
        return {k: d["selected"] is not None for k, d in data.items()}
    if uid == "repair-predictions":
        need(
            [(r["condition"], r["draw"]) for r in data["rounds"]]
            == [(c, i) for c in ("C5", "C6") for i in (1, 2, 3)],
            "图 20 轮次不全",
        )
        states = {v["group"]: True for v in data["selection"]["chosen"]}
        need(not states.keys() & data["selection"]["omitted"].keys(), "图 20 组状态冲突")
        states.update(dict.fromkeys(data["selection"]["omitted"], False))
        need(set(states) == {"corrected", "still_wrong"}, "图 20 未核验全部组")
    elif uid == "detection-examples":
        for k, v in data["selection"].items():
            need(
                v["state"] in ("selected", "no_case")
                and [r["batch"] for r in v["batches"]] == [1, 2, 3]
                and (v["state"] == "selected") == bool(v["chosen"]),
                k + " 缺轮或未运行",
            )
        states = {k: v["state"] == "selected" for k, v in data["selection"].items()}
        need(
            set(states) == {"added", "loss", "recovered_hit", "recovered_missed"}, "检测案例组不全"
        )
    elif uid == "interpolation-examples":
        for s in data["selection"]:
            need(
                s["status"] in ("selected", "empty_group")
                and [r["draw"] for r in s["history"]] == [1, 2, 3]
                and (s["status"] == "selected") == bool(s["winner"]),
                s["condition"] + " 缺轮或未运行",
            )
        states = {s["condition"]: s["status"] == "selected" for s in data["selection"]}
        need(set(states) == {"C5", "C6"}, "候选案例组不全")
    else:
        return {}
    need(sum(states.values()) == len(data["examples"]), f"{uid} 案例组数量错误")
    return states


def inspect(folder, item):
    uid = item["id"]
    result = item["result"]
    expected = result["files"]
    here = folder / uid
    need(not any(p.is_symlink() for p in here.rglob("*")), f"{uid} 产物路径含链接")
    files = {
        p.relative_to(folder).as_posix(): sha(p)
        for p in here.rglob("*")
        if p.is_file() and p.resolve() == p
    }
    need(files == expected and uid + "/detail.json" in files, f"{uid} 产物缺失、多出或被替换")
    groups = examples(uid, read(here / "detail.json")) if uid in OMITTED else {}
    state = result["automatic"]
    omitted = bool(groups) and not any(groups.values())
    if omitted:
        need(
            state == OMITTED[uid]
            and not any((here / ("figure." + ext)).exists() for ext in ("tex", "pdf", "svg")),
            f"{uid} 空例仍有图或失败误作省略",
        )
        if (here / "caption.json").exists():
            need(not read(here / "caption.json").get("reference"), f"{uid} 空例仍有引用")
        return dict(status="omitted", examples=groups, reference=None)
    need(state in ("passed", "svg-checked", "tex-checked"), f"{uid} 非空项未完成核验")
    figure = item["kind"] == "图"
    suffix = "figure.tex" if figure else "table.tex"
    tex = (here / suffix).read_text(encoding="utf-8")
    title = read(here / "caption.json")
    ref = item["reference"]
    link = r"\ref{" + ref + "}"
    label = r"\label{" + ref + "}"
    need(
        title["zh"]
        and title["en"]
        and link in tex
        and label in tex
        and tex.index(link) < tex.index(label),
        f"{uid} 双语题注、引用或标签不符",
    )
    if figure:
        need(
            all((here / f"figure.{ext}").stat().st_size for ext in ("svg", "pdf")), f"{uid} 缺图源"
        )
    return dict(status="exported", examples=groups, reference=ref)


def one(out, entry, job, guard):
    uid = entry["id"]
    folder = out / "items" / uid
    folder.mkdir(parents=True)
    result = dict(
        **entry,
        request={k: str(v) for k, v in job.items()},
        invocation="atsr-score --verify-presentation " + uid,
    )
    try:
        for path in (job[k] for k in ("receipt", "seal", "binding") if k in job):
            need(path.resolve() == path, f"来源路径含重定向 {path}")
        if entry["stage"] == "P0":
            need(
                document(job["receipt"], job["receipt_sha256"])["scope"] == "synthetic-Verify",
                "联合重放仅接受合成 P0",
            )
        guard.items += 1
        report = engine.export(folder, uid, **job)
        idx = folder / "index.json"
        index = document(idx, report["index_sha256"])
        need(
            index["mode"] == "synthetic-Verify"
            and index["formal_eligible"] is False
            and index["query"] == uid,
            "不允许非合成或错项导出",
        )
        (item,) = index["items"]
        need(all(item[k] == v for k, v in entry.items()), f"{uid} 登记错位")
        result.update(index=idx.relative_to(out).as_posix(), index_sha256=report["index_sha256"])
        if item["status"] != "checked":
            result.update(status=item["status"], error=item.get("error", str(item.get("missing"))))
        else:
            need(index["complete"] and not report["blocked"], f"{uid} 未执行完整")
            result.update(inspect(folder, item))
            result["result"] = item["result"]
            result["code"] = item["code"]
    except RUNTIME_ERRORS as exc:
        result.update(
            status="needs_source" if isinstance(exc, FileNotFoundError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
    return result


def counts(rows):
    return {
        status: {
            kind: [uid for uid, r in rows.items() if r["status"] == status and r["kind"] == kind]
            for kind in ("图", "表")
        }
        for status in sorted({r["status"] for r in rows.values()} | {"exported", "omitted"})
    }


def warmup(out):
    # 只初始化绘图字体及本地后端。冷环境的字体发现不计入重放调用。
    from unittest.mock import patch
    import platform

    platform.platform()
    with patch.dict(os.environ, MPLCONFIGDIR=str(out / "cache")):
        import matplotlib

        matplotlib.use("agg", force=True)
        from matplotlib.backends import backend_pdf, backend_svg
        from PIL import Image

        Image.init()
        return bool(backend_pdf and backend_svg)


def replay(out, jobs, entries, reverse):
    from .presentation_replay_checks import crosschecks

    order = list(entries)
    if reverse:
        order.reverse()
    rows = {}
    warmup(out)
    with guarded(out) as guard:
        for uid in order:
            rows[uid] = one(out, entries[uid], jobs[uid], guard)
            save(out / "items" / uid / "status.json", rows[uid])
        # 最后一项完成后再验一次，避免中途换件或不同输出相互影响。
        for uid, row in rows.items():
            if row["status"] in ("exported", "omitted"):
                try:
                    need(
                        sha(jobs[uid]["receipt"]) == jobs[uid]["receipt_sha256"],
                        uid + " 重放期间来源变化",
                    )
                    (item,) = document(out / row["index"], row["index_sha256"])["items"]
                    need(
                        inspect(out / "items" / uid, item)["status"] == row["status"],
                        uid + " 导出状态变化",
                    )
                except RUNTIME_ERRORS as exc:
                    row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    save(out / "items" / uid / "status.json", row)
        checks = crosschecks(out, rows)
    blocked = [k for k, row in rows.items() if row["status"] not in ("exported", "omitted")]
    failed = [k for k, v in checks.items() if v["status"] == "failed"]
    ok = not blocked and not failed and not any(guard.attempts.values())
    by_status = counts(rows)
    return dict(
        ok=ok,
        order=order,
        counts=by_status,
        totals={
            state: {k: len(ids) for k, ids in kinds.items()} for state, kinds in by_status.items()
        },
        exceptions={
            uid: [name for name, chosen in row.get("examples", {}).items() if not chosen]
            for uid, row in rows.items()
            if row.get("examples")
        },
        unpaired=[k for k, v in checks.items() if v["status"] == "different_sources"],
        items=rows,
        blocked=blocked,
        checks=checks,
        failed_checks=failed,
        activity=guard.report(),
        formal_pending=FORMAL_PENDING,
        external=[
            "表 64 四阶段计时核验",
            "十类变更、交付与恢复演练",
            "独立预期、模板校样及全量回归",
        ],
    )


def main(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False, description="六组 37 项合成档案离线重放")
    parser.add_argument("--verify-presentation", choices=["replay"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    try:
        entries = engine.catalog()
        registry = inventory(entries)
        jobs = manifest(args.manifest.absolute(), args.manifest_sha256, root, entries)
    except RUNTIME_ERRORS as exc:
        parser.error(str(exc))
    out = root / "demo" / "Verify" / uuid4().hex
    out.mkdir(parents=True)
    run = dict(
        entry="--verify-presentation replay",
        schema="atsr.presentation.replay.v1",
        mode="Verify",
        scope="synthetic-Verify",
        formal=False,
        formal_eligible=False,
        time=now(),
        registry=registry,
        manifest=str(args.manifest),
        manifest_sha256=args.manifest_sha256,
        code=engine.hashes(CODE),
        reverse=args.reverse,
    )
    try:
        need(set(run["code"]) == CODE, "重放模块不全")
        result = replay(out, jobs, entries, args.reverse)
        save(out / "index.json", result)
        digest = sha(out / "index.json")
        run.update(
            index="index.json",
            index_sha256=digest,
            **{k: v for k, v in result.items() if k != "items"},
        )
        need(sha(args.manifest) == args.manifest_sha256, "重放期间清单变化")
    except (KeyboardInterrupt, *RUNTIME_ERRORS) as exc:
        run.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    path = out / ("verification.json" if run["ok"] else "failure.json")
    save(path, run)
    print(path)
    if not run["ok"]:
        parser.error(run.get("error", "部分项目或跨项检查失败，见失败回执"))
