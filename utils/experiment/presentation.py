"""atsr-score 的 P7 只读核验与演示导出。仅分派已实现的图表。"""

import argparse
from pathlib import Path
from statistics import fmean, stdev
from uuid import uuid4

from utils.io import need, now, read, save, sha
from .presentation_catalog import catalog, select

MAIN = "recognition-main"
# 仅由工程代码登记入口。外部扩展表没有选择 Python 模块的权限。
MODULES = {
    MAIN: "presentation_59a",
    "c5-flips": "presentation_flips",
    "equal-budget": "presentation_selection",
    "selection-quality": "presentation_selection",
    "candidate-evidence": "presentation_ranking",
    "candidate-density": "presentation_ranking",
    "added-evidence": "presentation_ranking",
    "gate-sweep": "presentation_gate",
    "gate-thresholds": "presentation_gate",
    "no-evidence": "presentation_gate",
    "writeback-effect": "presentation_writeback",
    "offset-states": "presentation_writeback",
    "pad-ablation": "presentation_thresholds",
    "threshold-transfer": "presentation_thresholds",
    "threshold-policies": "presentation_thresholds",
    "amplitude-endpoints": "presentation_amplitude",
    "endpoint-detection": "presentation_amplitude",
    "interpolation-errors": "presentation_candidates",
    "interpolation-examples": "presentation_candidates",
    "missing-examples": "presentation_missing",
    "motion-tail": "presentation_sampling",
    "joint-sampling": "presentation_sampling",
    "weight-stability": "presentation_sampling",
    "detection-transitions": "presentation_detection",
    "detection-examples": "presentation_detection",
    "confusion-c5": "presentation_states",
    "prediction-states": "presentation_states",
    "repair-predictions": "presentation_cases",
    "recognition-controls": "presentation_controls",
    "recognition-ablation": "presentation_controls",
    "module-scope": "presentation_controls",
    "endpoint-predictions": "presentation_endpoints",
    "fill-overall": "presentation_recovery",
    "fill-modified": "presentation_recovery",
    "offset-endpoints": "presentation_recovery",
    "remaining-points": "presentation_residual",
    "dependent-components": "presentation_residual",
    "residual-error": "presentation_residual",
}
SCORING = Path(__file__).parent / "scoring"
JOINT = {
    "presentation_cases",
    "presentation_controls",
    "presentation_endpoints",
    "presentation_missing",
}
EARLY = {
    "presentation_sampling": "P0",
    "presentation_detection": "P1",
    "presentation_thresholds": "P2",
    "presentation_amplitude": "P2",
    "presentation_candidates": "P3",
    "presentation_selection": "P3",
    "presentation_ranking": "P3",
    "presentation_gate": "P3",
    "presentation_writeback": "P3",
}
EARLY_SCHEMA = {
    "P0": {"atsr.presentation.sampling.v1"},
    "P1": {"atsr.pad.verify.v1"},
    "P2": {"atsr.presentation.d3.v1", "atsr.presentation.d4.v1"},
    "P3": {"atsr.sor.stage.v1", "atsr.presentation.d6.v1", "atsr.sor.matched.v1"},
}
P4_SCHEMA = {
    "fill-overall": "atsr.ofmr.D11.v1",
    "fill-modified": "atsr.ofmr.D11.v1",
    "offset-endpoints": "atsr.ofmr.D12.v1",
    "remaining-points": "atsr.ofmr.D13a.v1",
    "dependent-components": "atsr.ofmr.rmfm.v1",
    "residual-error": "atsr.rmfm.D14.v1",
}
P4_READERS = {"scoring/presentation_archive", "pad_contract", "inputs/build"}
JOIN = "atsr.presentation.ofmr.join.v1"
# 以本文件所在目录为根。共享入口与各项的实际依赖分开，新增入口不会改变既有单件的依赖清单。
ENTRY = {"ofmr_cli", "presentation", "presentation_catalog", "../io"}
P6_READERS = {
    "scoring/presentation_archive",
    "scoring/presentation_59a",
    "scoring/recognition",
    "recognition_contract",
    "recognition_execution",
    "pad_contract",
    "inputs/build",
    "inputs/manifests",
}
CONTROL = {"scoring/presentation_control_values"}
RESIDUAL = {
    "scoring/presentation_residual_tables",
    "scoring/presentation_residual_evidence",
    "inputs/manifests",
}
SAMPLING = {"scoring/presentation_sampling_plot", "scoring/presentation_sampling_summary"}
CASE_HELPERS = {
    "scoring/presentation_case_plot",
    "scoring/presentation_cases",
    "scoring/presentation_59a",
    "scoring/recognition",
    "recognition_contract",
    "../readers/anatomy",
}
DETECTION = CASE_HELPERS | {
    "scoring/presentation_detection_plot",
    "scoring/presentation_detection_evidence",
    "inputs/manifests",
}
AMPLITUDE = {"scoring/presentation_amplitude_plot", "scoring/presentation_amplitude_pairs"}
CANDIDATES = CASE_HELPERS | {
    "inputs/manifests",
    "scoring/presentation_candidates_plot",
    "scoring/presentation_candidates_evidence",
}
THRESHOLD = {
    "inputs/manifests",
    "scoring/presentation_threshold_evidence",
    "scoring/presentation_threshold_tables",
}
RANKING = {"scoring/presentation_ranking_evidence", "inputs/manifests", "../readers/anatomy"}
RANK_PLOT = RANKING | CASE_HELPERS | {"scoring/presentation_ranking_plot"}
GATE = {
    "scoring/presentation_gate_evidence",
    "scoring/presentation_gate_plot",
    "../readers/anatomy",
    "inputs/manifests",
}
WRITEBACK = {"scoring/presentation_writeback_evidence", "inputs/manifests"}
SELECTION = {"scoring/presentation_selection_evidence", "inputs/manifests"}
EXTRA = {
    "equal-budget": SELECTION | {"scoring/presentation_selection_table"},
    "selection-quality": SELECTION | CASE_HELPERS | {"scoring/presentation_selection_plot"},
    "candidate-evidence": RANK_PLOT,
    "candidate-density": RANK_PLOT,
    "added-evidence": RANKING,
    "gate-sweep": GATE,
    "gate-thresholds": GATE,
    "no-evidence": GATE,
    "writeback-effect": WRITEBACK | {"scoring/presentation_writeback_table"},
    "offset-states": WRITEBACK | CASE_HELPERS | {"scoring/presentation_writeback_plot"},
    "pad-ablation": THRESHOLD,
    "threshold-policies": THRESHOLD,
    "threshold-transfer": THRESHOLD | CASE_HELPERS | {"scoring/presentation_threshold_plot"},
    "amplitude-endpoints": AMPLITUDE,
    "endpoint-detection": AMPLITUDE,
    "interpolation-errors": CANDIDATES,
    "interpolation-examples": CANDIDATES,
    "joint-sampling": SAMPLING | {"scoring/presentation_sampling_draws"},
    "weight-stability": SAMPLING,
    "motion-tail": SAMPLING,
    "detection-examples": DETECTION | {"scoring/presentation_detection_examples"},
    "detection-transitions": DETECTION,
    "missing-examples": {
        "scoring/presentation_missing_plot",
        "scoring/presentation_missing_values",
        "scoring/presentation_case_plot",
        "scoring/presentation_cases",
        "../readers/anatomy",
        "scoring/presentation_residual_evidence",
        "scoring/presentation_control_values",
    },
    "remaining-points": RESIDUAL,
    "dependent-components": RESIDUAL,
    "residual-error": RESIDUAL,
    "confusion-c5": {"scoring/presentation_matrix"},
    "c5-flips": CASE_HELPERS
    | {"presentation_extensions", "scoring/presentation_states", "scoring/presentation_flips_plot"},
    "endpoint-predictions": CONTROL
    | {
        "scoring/presentation_matrix",
        "scoring/presentation_states",
        "scoring/presentation_endpoint_plot",
    },
    "fill-overall": {"scoring/presentation_recovery_tables"},
    "fill-modified": {"scoring/presentation_recovery_tables"},
    "offset-endpoints": {"scoring/presentation_recovery_tables"},
    "repair-predictions": {"scoring/presentation_case_plot", "../readers/anatomy"},
    "module-scope": CONTROL,
    "recognition-controls": CONTROL | {"scoring/presentation_intervals"},
    "recognition-ablation": CONTROL | {"scoring/presentation_intervals"},
}


def dependencies(uid):
    readers = P4_READERS if uid in P4_SCHEMA or MODULES[uid] in EARLY else P6_READERS
    return readers | {"scoring/" + MODULES[uid]} | EXTRA.get(uid, set())


def hashes(names):
    return {
        name: sha(path)
        for name in sorted(names)
        if (path := Path(__file__).parent / (name + ".py")).is_file()
    }


class MissingFont(ValueError):
    """已登记图表缺少所需字体，可独立复算其他图表。"""


def available(uid):
    return uid in MODULES and (SCORING / (MODULES[uid] + ".py")).is_file()


def check_stage(uid, schema, source=None):
    """批量核验时，其他项目的合格归档只意味着本项尚缺独立来源。"""
    stage = EARLY.get(MODULES[uid])
    if (schema == "atsr.presentation.verify.v1") != (uid == "c5-flips"):
        raise FileNotFoundError(f"{uid} 需要对应阶段的独立签收")
    if schema == "atsr.pad.verify.v1" and source is not None:
        purpose = source.get("experiment", source.get("purpose"))
        rows = {
            "1.2": {"pad-ablation"},
            "1.3A": {"threshold-transfer"},
            "1.3B": {"threshold-policies", "threshold-transfer"},
            "1.4A": {"amplitude-endpoints"},
            "1.4B": {"amplitude-endpoints", "endpoint-detection"},
        }
        if purpose in rows:
            if uid not in rows[purpose]:
                raise FileNotFoundError(f"{uid} 需要单独的评分回执")
            return
    if (schema == "atsr.presentation.d3.v1" and uid != "threshold-transfer") or (
        schema == "atsr.presentation.d4.v1" and MODULES[uid] != "presentation_amplitude"
    ):
        raise FileNotFoundError(f"{uid} 缺独立评分回执")
    if (schema == "atsr.sor.matched.v1") != (MODULES[uid] == "presentation_selection"):
        if schema in EARLY_SCHEMA["P3"]:
            raise FileNotFoundError(f"{uid} 需要另一个 P3 评分分支")
    if schema == "atsr.presentation.d6.v1" and uid != "candidate-evidence":
        raise FileNotFoundError(f"{uid} 需要单独的评分回执")
    if schema == "atsr.sor.stage.v1" and source is not None:
        stages = {
            "offsets": {"interpolation-errors", "interpolation-examples"},
            "ranking": {"candidate-evidence", "candidate-density"},
            "gate": {"candidate-evidence", "added-evidence", "no-evidence"},
            "sweep": {"gate-sweep", "gate-thresholds"},
            "writeback": {"writeback-effect", "offset-states"},
        }
        branch = source.get("stage")
        if branch in stages and uid not in stages[branch]:
            raise FileNotFoundError(f"{uid} 缺对应 P3 评分来源")
        if branch == "gate" and isinstance(source.get("report"), dict):
            required = "D9" if uid == "no-evidence" else "D8"
            other = "D8" if required == "D9" else "D9"
            if other in source["report"] and required not in source["report"]:
                raise FileNotFoundError(f"{uid} 需要 {required} 配对")
    for group, versions in EARLY_SCHEMA.items():
        if schema in versions:
            if stage != group:
                raise FileNotFoundError(f"{uid} 缺对应来源，不能使用 {group} 回执")
            return
    target = stage or P4_SCHEMA.get(uid, "atsr.mpgcn.verify.v1")
    if uid == "offset-endpoints" and schema == JOIN:
        return
    if schema != target and schema in (*P4_SCHEMA.values(), "atsr.mpgcn.verify.v1", JOIN):
        raise FileNotFoundError(f"{uid} 需要 {target} 回执及独立摘要")


def generate(out, uid, receipt, receipt_sha256, seal, binding, batch=False, panel=None, row=None):
    if batch:
        from .scoring.presentation_archive import document

        source = document(receipt, receipt_sha256)
        check_stage(uid, source["schema"], source)
    if uid == "c5-flips":
        from .scoring.presentation_flips import export as flip_chart

        need(seal is None and binding is None, "翻转图只接收表 60 签收")
        return flip_chart(out, row, receipt, receipt_sha256)
    if uid == MAIN:
        return table(out, receipt, receipt_sha256, seal, binding)
    module = MODULES[uid]
    if module in JOINT:
        from .scoring.presentation_archive import document, DEDICATED

        if document(receipt, receipt_sha256)["entry"] == DEDICATED:
            raise FileNotFoundError(f"{uid} 需要联合评分归档")
    if module == "presentation_states":
        from .scoring.presentation_states import export as build
    elif module == "presentation_cases":
        from .scoring.presentation_cases import export as build
    elif module == "presentation_controls":
        from .scoring.presentation_controls import export as build
    elif module == "presentation_endpoints":
        from .scoring.presentation_endpoints import export as build
    elif module == "presentation_recovery":
        from .scoring.presentation_recovery import export as build
    elif module == "presentation_residual":
        from .scoring.presentation_residual import export as build
    elif module == "presentation_missing":
        from .scoring.presentation_missing import export as build

        return build(out, uid, receipt, receipt_sha256, seal, binding, panel=panel)
    elif module == "presentation_sampling":
        from .scoring.presentation_sampling import export as build
    elif module == "presentation_detection":
        from .scoring.presentation_detection import export as build
    elif module == "presentation_thresholds":
        from .scoring.presentation_thresholds import export as build
    elif module == "presentation_amplitude":
        from .scoring.presentation_amplitude import export as build
    elif module == "presentation_selection":
        from .scoring.presentation_selection import export as build
    elif module == "presentation_ranking":
        from .scoring.presentation_ranking import export as build
    elif module == "presentation_gate":
        from .scoring.presentation_gate import export as build
    elif module == "presentation_writeback":
        from .scoring.presentation_writeback import export as build
    elif module == "presentation_candidates":
        from .scoring.presentation_candidates import export as build
    else:
        raise ValueError(f"未登记的生成入口 {uid}")
    return build(out, uid, receipt, receipt_sha256, seal, binding)


NAMES = {
    "C0": "Clean",
    "C1": "Rand",
    "C2": "Part-5f",
    "C3": "Off-1L",
    "C4": "Off-2L",
    "C5": "Rand + Off-2L",
    "C6": "Part-5f + Off-2L",
    "C7": "Rand + Off-1L",
    "C13": "Off-2L(U)",
}
HEADER = r"实验条件 & Clean-Ref (\%) & Unrepaired (\%) & AT-SR (\%) & 识别准确率变化（pp） \\"
COLUMNS = ("clean", "raw", "full", "full_minus_raw_pp")


def caption(n):
    return dict(
        zh="不同输入条件下修复前后的群体活动识别表现（合成演示）",
        en="Group activity recognition before and after repair across input conditions (synthetic demonstration)",
        note=f"合成测试集每轮共 {n:,} 个片段，无排除。多类准确率（MCA）按片段等权计算。Clean-Ref 与 Clean 条件各计一次，"
        "其余结果为三轮均值及样本标准差。识别准确率变化逐轮按 AT-SR 减 Unrepaired 计算，以百分点（pp）表示。",
        note_en=f"MCA weights all {n:,} synthetic test clips equally, with no exclusions. Clean-Ref and Clean are evaluated once. "
        "Other values show the mean and sample standard deviation over three draws. "
        "Differences are AT-SR minus Unrepaired within each draw, in percentage points.",
        reference=r"表~\ref{tab:recognition-main} 比较了各输入条件下的多类准确率。"
        "L 表示参考躯干尺度，加号表示叠加两种扰动。",
    )


def number(mean, sd, difference):
    # 三轮净翻转恰好相消时，浮点均值仍可能非零。仅按最终读数决定是否显示符号。
    value = f"{abs(mean):.3f}"
    if difference and value != "0.000":
        value = ("+" if mean > 0 else "−") + value
    return value if sd is None else f"{value} ± {sd:.3f}"


def render(data, titles):
    rows = []
    for c in data["order"]:
        stats = data["table59a"][c]["summary"]
        cells = [c + "~" + NAMES[c]]
        for k in COLUMNS:
            change = k == COLUMNS[-1]
            summary, scale = (stats[k], 1) if change else (stats[k]["mca"], 100)
            sd = summary["sd"]
            cells.append(
                number(summary["mean"] * scale, None if sd is None else sd * scale, change)
            )
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(
        [
            titles["reference"],
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{" + titles["zh"] + "}",
            r"\label{tab:recognition-main}",
            r"\caption*{Table~\thetable\quad " + titles["en"] + "}",
            r"\zihao{-5}\rmfamily\songti",
            r"\setlength{\tabcolsep}{2pt}",
            r"\renewcommand{\arraystretch}{1.32}",
            r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}lrrrr@{}}",
            r"\toprule",
            HEADER,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}\par\vspace{3pt}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def check_table(data, tex, titles):
    """读回实际 TeX 行。仅用判对数和翻转数重算展示值，避免从舍入后的列作差。"""
    lines = tex.splitlines()
    n = len(data["roster"])
    need(titles == caption(n) and tex == render(data, titles), "题注、标题、单位或表格版本错误")
    rows = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    need(data["order"] == list(NAMES) and len(rows) == len(NAMES), "条件行数或顺序错误")
    cells = {}
    for c, line in zip(data["order"], rows, strict=True):
        rounds = data["table59a"][c]["rounds"]
        name, *readings = line.removesuffix(r" \\").split(" & ")
        need(name == c + "~" + NAMES[c] and len(readings) == 4, f"表格条件或列数错误 {c}")
        cells[c] = {}
        for k, displayed in zip(COLUMNS, readings, strict=True):
            change = k == COLUMNS[-1]
            ratios = []
            for r in rounds[:1] if k == "clean" else rounds:
                v = r["full_minus_raw"] if change else data["metrics"][r[k]]
                need(v["n"] == n, f"分母错误 {c}/{k}")
                ratios.append(100 * (v["pf"] - v["nf"] if change else v["correct"]) / n)
            sd = stdev(ratios) if len(ratios) > 1 else None
            mean = fmean(ratios)
            need(displayed == number(mean, sd, change), f"读数错误 {c}/{k}")
            cells[c][k] = dict(
                unit="pp" if change else "%",
                displayed=displayed,
                per_draw=ratios,
                mean=mean,
                sd=sd,
                n=len(ratios),
                denominator=n,
            )
    return cells


def table(out, receipt, receipt_sha256, seal, binding):
    from .scoring.presentation_59a import rebuild
    from .scoring.presentation_archive import open_archive

    data = rebuild(*open_archive(receipt, receipt_sha256, seal, binding))
    root = out / MAIN
    root.mkdir()
    data["condition_names"] = NAMES
    save(root / "detail.json", data)
    titles = caption(len(data["roster"]))
    save(root / "caption.json", titles)
    path = root / "table.tex"
    path.write_text(render(data, titles), encoding="utf-8")
    checked = check_table(
        read(root / "detail.json"), path.read_text(encoding="utf-8"), read(root / "caption.json")
    )
    save(root / "cells.json", checked)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        pieces=len(data["pieces"]),
        cases=len(data["cases"]),
        conditions=len(data["order"]),
        members=len(data["roster"]),
        cell_count=sum(map(len, checked.values())),
        source=data["source"],
        automatic="tex-checked",
        template="not_run",
        printing="not_run",
    )


def export(
    out,
    query,
    receipt=None,
    receipt_sha256=None,
    seal=None,
    binding=None,
    additions=(),
    numbers=None,
    panel=None,
    extension_spec=None,
):
    registration = None
    if extension_spec is not None:
        from .presentation_extensions import release

        entries, registration = release(extension_spec)
        save(out / "registration.json", registration)
    else:
        entries = catalog(additions, numbers)
    rows = select(entries, query)
    if panel is not None:
        need(
            len(rows) == 1 and rows[0]["id"] == "missing-examples" and panel in ("19a", "19b"),
            "--panel 仅支持图 19 的 19a 或 19b",
        )
    requested = any(v is not None for v in (receipt, receipt_sha256, seal, binding))
    if requested:
        need(receipt is not None and receipt_sha256 is not None, "须同时提供评分回执与独立摘要")
        need(any(available(row["id"]) for row in rows), "该项尚无离线导出入口")
    index = dict(
        schema="atsr.presentation.index.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        query=query,
        items=rows,
    )
    if registration is not None:
        index["registration_sha256"] = sha(out / "registration.json")
    for row in rows:
        uid = row["id"]
        if not available(uid):
            row.update(status="registered", missing=["该项离线导出入口", row["source"]])
        elif not requested:
            missing = (
                [f"P4 {P4_SCHEMA[uid]} 回执及独立摘要"]
                if uid in P4_SCHEMA
                else ["P6 评分回执及独立摘要", "对应封存和标签绑定"]
            )
            if uid == "c5-flips":
                missing = ["已验表 60 的 P7 签收及独立摘要"]
            if MODULES[uid] in EARLY:
                missing = [f"{EARLY[MODULES[uid]]} 图表来源及独立摘要"]
            row.update(status="needs_source", missing=missing)
        else:
            row["code"] = hashes(dependencies(uid))
            try:
                missing = dependencies(uid) - row["code"].keys()
                need(not missing, f"缺少生成代码 {sorted(missing)}")
                result = generate(
                    out,
                    uid,
                    receipt,
                    receipt_sha256,
                    seal,
                    binding,
                    query == "all",
                    panel,
                    **({"row": row} if uid == "c5-flips" else {}),
                )
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                OverflowError,
                RuntimeError,
                ImportError,
            ) as exc:
                status = "failed"
                if isinstance(exc, MissingFont) or (
                    isinstance(exc, FileNotFoundError)
                    and ("ATSR_FONT" in str(exc) or "ATSR_ARIAL" in str(exc))
                ):
                    status = "needs_font"
                elif isinstance(exc, FileNotFoundError) or isinstance(
                    exc.__cause__, FileNotFoundError
                ):
                    status = "needs_source"
                row.update(status=status, error=f"{type(exc).__name__}: {exc}")
            else:
                if (
                    MODULES[uid] == "presentation_sampling"
                    and result.get("scope") == "training-summary-Verify"
                ):
                    index["mode"] = "training-summary-Verify"
                row.update(status="checked", result=result)
    blocked = [r["id"] for r in rows if requested and r["status"] != "checked"]
    index["complete"] = not blocked
    save(out / "index.json", index)
    return dict(
        index="index.json",
        index_sha256=sha(out / "index.json"),
        selected=len(rows),
        blocked=blocked,
        exported=[r["id"] for r in rows if r["status"] == "checked"],
    )


def dispatch():
    parser = argparse.ArgumentParser(allow_abbrev=False, description="P7 Verify 图表登记与离线复算")
    parser.add_argument(
        "--verify-presentation",
        dest="query",
        required=True,
        help="all、稳定标识或 位置/小节/类型/工作号",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--change", action="append", help="impact 变更类型，可重复或传 all")
    parser.add_argument("--compare", type=Path, help="impact 另一个表 60 的 P7 合成签收")
    parser.add_argument("--compare-sha256", help="另一个表 60 签收的独立摘要")
    parser.add_argument("--panel", choices=("19a", "19b"), help="仅复核图 19 的指定子图")
    parser.add_argument("--extension", type=Path, help="可选 JSON 扩展登记和显示编号")
    parser.add_argument("--receipt", type=Path, help="该项对应的评分 verification.json")
    parser.add_argument("--receipt-sha256", help="独立保存的评分回执摘要")
    parser.add_argument("--seal", type=Path, help="搬迁后的 seal.json 或本项指定的预测封存")
    parser.add_argument(
        "--binding", type=Path, help="搬迁后的合成 binding.json 或本项指定的关联封存"
    )
    args = vars(parser.parse_args())
    root = args.pop("output_root").resolve()
    for field in ("receipt", "seal", "binding", "compare"):
        path = args[field]
        if path:
            if root.is_relative_to(path.resolve().parent):
                parser.error("不得在来源运行目录内写入")
    out = root / "demo" / "Verify" / uuid4().hex
    out.mkdir(parents=True)
    modules = ENTRY.union(*(dependencies(uid) for uid in MODULES if available(uid)))
    run = dict(
        schema="atsr.presentation.verify.v1",
        entry="--verify-presentation",
        mode="Verify",
        scope="synthetic",
        formal=False,
        formal_eligible=False,
        time=now(),
        request={k: str(v) for k, v in args.items() if v is not None},
        shared_code=hashes(ENTRY),
        code=hashes(modules),
    )
    try:
        extension = args.pop("extension")
        if extension:
            from .scoring.presentation_archive import document

            run["extension_sha256"] = sha(extension)
            spec = document(extension, run["extension_sha256"])
            args["extension_spec"] = spec
        impact_args = {k: args.pop(k) for k in ("change", "compare", "compare_sha256")}
        if args["query"] == "impact":
            from .presentation_impact import preview

            run["code"].update(hashes({"presentation_impact", "presentation_extensions"}))
            result = preview(out, **args, **impact_args)
        else:
            need(not any(v is not None for v in impact_args.values()), "变更参数只适用 impact")
            result = export(out, **args)
        index = read(out / "index.json")
        run["scope"] = index["mode"].removesuffix("-Verify")
        if result["blocked"]:
            items = index["items"]
            reason = next((r["error"] for r in items if "error" in r), "部分图表尚未实现")
            failure = out / "failure.json"
            save(failure, dict(**run, **result, ok=False, affected=result["blocked"], error=reason))
            print(failure)
            parser.error(reason)
        target = out / "verification.json"
        save(target, dict(**run, ok=True, **result))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
    ) as exc:
        failure = out / "failure.json"
        save(
            failure,
            dict(**run, ok=False, affected=args["query"], error=f"{type(exc).__name__}: {exc}"),
        )
        print(failure)
        parser.error(str(exc))
    print(target)
