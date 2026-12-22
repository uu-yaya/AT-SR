"""表 64 的只读 P6 交接核验。未测字段与合成时钟演练分别输出。"""

from hashlib import sha256
import json
from os.path import abspath
from pathlib import Path

from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..mpgcn_verify import config, dispatch, version
from ..pad_contract import checked_json, key
from . import timing_events as timing

STAGES = ("配置与输入", "验证集检查", "前置统计与处理", "结果汇总与案例核验")
SOURCES = (
    ["proof", "chain.json", "seal.json:ticket,version,grant"],
    [],
    ["c0", "gaps", "table62_sources", "table62[].rounds[].templates", "association"],
    [
        "table59a",
        "table59b",
        "table60",
        "table61",
        "table62",
        "figure_sources",
        "intervals.json",
    ],
)
NAMES = ("输入修复", "四路特征构建与屏蔽", "模型推理", "完整流程")
CAPTION = (
    "合成核验的阶段记录与未测项目",
    "Stage evidence and unmeasured items in synthetic verification",
)


def _verify_run(run, entry):
    need(
        run["schema"] == "atsr.mpgcn.verify.v1"
        and run["entry"] == entry
        and run["ok"] is True
        and run["mode"] == "Verify"
        and run["scope"] == "synthetic"
        and run["formal"] is False
        and run["formal_eligible"] is False,
        f"Expected successful synthetic Verify receipt for {entry}",
    )


def _handoff(report, prediction):
    handoff = report["table64"]
    stages = handoff["stages"]
    need(len(stages) == len(STAGES), "Missing or extra table 64 stages")
    for i, item in enumerate(stages):
        name = STAGES[i]
        need(item["stage"] == name, f"Expected stage {name}")
        if i == 1:
            need(
                item["status"] == "not_run"
                and item["reason"] == "synthetic only"
                and item["examples"] == ["C1", "C2", "C5", "C6", "C14"],
                "Validation must remain not_run",
            )
            continue
        need(
            item["status"] == "synthetic-Verify" and item["sources"] == SOURCES[i],
            f"Different stage evidence at {name}",
        )
        for source in SOURCES[i]:
            if "." not in source:
                need(report[source], f"Missing {name} evidence: {source}")
    need(stages[0]["config_sha256"] == rc.CONFIG_SHA, "Different recognition config")
    key(stages[0]["admission_sha256"])
    for row in report["table62"]:
        need(
            row["rounds"] and all(r["templates"] for r in row["rounds"]),
            "Missing table 62 template references",
        )

    raw = handoff["timing"]
    env = prediction["environment"]
    need(
        raw["environment"] == env
        and raw["hardware"] == env["platform"]
        and raw["network"] == "author-mpgcn-initialized-untrained"
        and type(raw["batch_size"]) is int
        and raw["batch_size"] == config()["dataset_args"]["eval_batch_size"]
        and raw["backend"]
        == dict(
            device="cpu",
            dtype="float32",
            threads=1,
            **{k: env[k] for k in ("python", "numpy", "torch")},
        ),
        "Different P6 prediction environment or batch size",
    )
    need(
        raw["measured"] is False
        and all(
            raw[k] is None
            for k in (*timing.WINDOWS, "warmup", "synchronization", "file_io")
        ),
        "P6 duration and unmeasured fields must remain null",
    )
    return handoff


def _rounds(report, chain, sources):
    members = list(rc.tokens())
    need(
        fp(report["roster"]) == fp(rc.roster())
        and report["classes"] == list(rc.CLASSES),
        "Different synthetic roster or classes",
    )
    refs = report["table62_sources"]
    assignment = report["assignment"]
    need(
        refs["members_sha256"] == sources["members_sha256"] == fp(members)
        and fp(assignment) == fp(chain["assignment"]) == fp(sources["assignment"])
        and len(assignment) == len(members),
        "Different roster or template assignment",
    )
    for doc in (report, chain):
        need(len(doc["members"]) == len(members), "Missing or extra members")
        for i, token in enumerate(members):
            need(doc["members"][i] == token, f"Different ordered member at index {i}")
    plan = rc.expand(["AT-SR:C5"])
    rounds = report["table59a"]["C5"]["rounds"]
    need(len(rounds) == len(plan), "Missing or extra C5 draws")
    result = []
    for row, (piece, job) in zip(rounds, plan.items()):
        ref = refs["pieces"][piece]
        projected = sources["pieces"][piece]
        templates = chain["pieces"][piece]
        records = report["records"][piece]
        need(
            row["draw"] == job["draw"]
            and row["full"] == piece
            and row["raw"] == rc.name(rc.RAW, "C5", job["draw"])
            and ref["job"] == fp(piece)
            and len(templates) > 0
            and ref["templates"] == templates
            and all(
                ref[k] == projected[k] for k in ("job", "source", "templates", "calls")
            )
            and len(records) == job["n"] == len(members),
            f"Missing or different C5 projection: {piece}",
        )
        for i, (record, slot) in enumerate(zip(records, assignment)):
            need(
                type(slot) is int
                and slot == i % len(templates)
                and record["case"] == templates[slot]
                and chain["owners"][record["case"]]["call"] == ref["calls"][slot],
                f"{piece} index {i}: wrong member, template or call",
            )
        result.append(
            dict(
                piece=piece,
                draw=job["draw"],
                input_id=job["input_id"],
                source=key(ref["source"]),
                members=members,
                cases_sha256=fp([r["case"] for r in records]),
            )
        )
    return result


def _wire_sha(value):
    """P6 使用 utils.io.save 的 UTF-8 缩进编码和末尾换行。"""
    text = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )
    return sha256((text + "\n").encode("utf-8")).hexdigest()


def _check_seal(path, report, prediction):
    """现场复核合成预测封存登记，不解包样本或加载权重。"""
    from .. import recognition_execution

    seal = checked_json(Path(abspath(path)), prediction["seal_sha256"])
    recognition_execution.check(seal)
    ticket, grant = seal["ticket"], seal["grant"]
    network = seal["version"]["network"]
    table = report["table64"]
    refs = report["table62_sources"]
    need(
        _wire_sha(grant) == report["grant_sha256"]
        and _wire_sha(ticket) == grant["ticket_sha256"] == refs["ticket_sha256"]
        and grant["admission_sha256"] == table["stages"][0]["admission_sha256"]
        and grant["binding_sha256"] == report["binding_sha256"]
        and grant["schema"] == ticket["schema"] == report["schema"]
        and ticket["mode"] == "synthetic-Verify"
        and ticket["members"] == report["members"]
        and ticket["assignment"] == report["assignment"]
        and ticket["model"] == seal["before"] == seal["after"] == refs["model"],
        "Different prediction admission, ticket, model or roster",
    )
    need(
        network["mode"] == "Verify"
        and network["formal_eligible"] is False
        and network["input_version"]["files"][rc.CONFIG] == rc.CONFIG_SHA
        and network["contract"]["config_sha256"] == report["version"]["config"]
        and network["contract"]["features"] == ["J", "V", "B", "M"]
        and network["classes"] == report["classes"]
        and seal["execution"]["environment"] == fp(prediction["environment"])
        and seal["execution"]["command"] == fp(prediction["command"])
        and seal["execution"]["id"] == prediction["execution_id"]
        and all(
            network[k] == table["timing"][k]
            for k in ("network", "backend", "batch_size")
        ),
        "Different prediction implementation, features or batch settings",
    )
    for piece in rc.expand(["AT-SR:C5"]):
        job = ticket["jobs"][fp(piece)]
        ref = refs["pieces"][piece]
        need(
            job["method"] == rc.FULL
            and job["source"] == ref["source"]
            and [fp([rc.FULL, sid, job["basis"]]) for sid in job["inputs"]]
            == ref["templates"],
            f"{piece}: different prediction tasks",
        )


def read_matrix(source, receipt_sha256, prediction_seal=None):
    """只使用已独立保管摘要的联合评分回执及其同目录文件，不追随历史路径。"""
    source = Path(abspath(source))
    run = checked_json(source, receipt_sha256)
    _verify_run(run, "--score-recognition-matrix")
    hashes = dict(
        receipt_sha256=receipt_sha256,
        report_sha256=run["report_sha256"],
        chain_sha256=run["chain_sha256"],
        intervals_sha256=run["intervals"]["report_sha256"],
    )
    report, chain, intervals = (
        checked_json(source.parent / (name + ".json"), hashes[name + "_sha256"])
        for name in ("report", "chain", "intervals")
    )
    need(
        report["schema"] == "atsr.recognition.synthetic.comparison.v1"
        and chain["schema"] == "atsr.verify.chain.v1"
        and intervals["schema"] == "atsr.recognition.synthetic.comparison.intervals.v1"
        and report["mode"] == intervals["mode"] == "synthetic-Verify"
        and report["formal_eligible"] is False
        and intervals["formal_eligible"] is False
        and run["forward_calls"] == 0
        and report["chain_sha256"] == hashes["chain_sha256"]
        and report["intervals_sha256"] == hashes["intervals_sha256"]
        and report["classes"] == intervals["classes"]
        and intervals["draw_order"] == rc.config()["draws"],
        "Incompatible P6 scoring archive",
    )
    for stem, doc in (("chain", chain), ("matrix", report)):
        expected = version(f"utils/experiment/scoring/recognition_{stem}.py")
        actual = doc["version"]
        need(
            expected["config"] == actual["config"]
            and all(actual["files"][k] == v for k, v in expected["files"].items()),
            f"Different P6 {stem} version",
        )
    prediction = chain["levels"][0]
    _verify_run(prediction, "--predict-comparison")
    refs = report["table62_sources"]
    model = key(prediction["model_sha256"])
    need(
        model == fp([refs["model"]] * 2)
        and refs["model"] == intervals["sources"]["model"]
        and refs["ticket_sha256"] == intervals["sources"]["ticket_sha256"]
        and run["pieces"] == prediction["pieces"] == len(rc.expand(["all"]))
        and run["members"] == prediction["members"] == run["pieces"] * len(rc.tokens())
        and all(
            key(report[k]) == intervals[k] == run["intervals"][k]
            for k in ("seal_sha256", "grant_sha256", "binding_sha256")
        )
        and report["seal_sha256"] == prediction["seal_sha256"]
        and report["grant_sha256"] == prediction["grant_sha256"],
        "Different P6 seal, model, membership or interval source",
    )
    handoff = _handoff(report, prediction)
    if prediction_seal is not None:
        _check_seal(prediction_seal, report, prediction)
    return handoff, dict(
        sources=hashes,
        seal_sha256=key(report["seal_sha256"]),
        model_sha256=model,
        ticket_sha256=key(refs["ticket_sha256"]),
        config_sha256=rc.CONFIG_SHA,
        condition="C5",
        method=rc.FULL,
        split=rc.SPLIT,
        batch_size=handoff["timing"]["batch_size"],
        rounds=_rounds(report, chain, intervals["sources"]),
    )


def table_source(report):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\rmfamily\zihao{-5}\songti",
        r"\setlength{\parskip}{0pt}",
        r"\caption{" + CAPTION[0] + r"}\label{tab:atsr-stage-verify}",
        r"Table~\thetable\quad " + CAPTION[1] + r"\par\smallskip",
        r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}lll@{}}",
        r"\toprule",
        r"阶段 & 状态 & 核验依据 \\",
        r"\midrule",
    ]
    evidence = (
        "配置、封存登记与成员清单"
        if report["seal_rechecked"]
        else "配置与成员清单，封存依据见原回执",
        "仅有合成输入",
        "端点、特征与关联记录",
        "逐轮汇总及案例索引",
    )
    for stage, proof in zip(report["table64"]["stages"], evidence, strict=True):
        status = "未运行" if stage["status"] == "not_run" else "合成核验"
        lines.append(f"{stage['stage']} & {status} & {proof}" + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}\par\smallskip",
            "输入修复、特征构建与屏蔽、模型推理和完整流程均未实测。" + r"\par",
        ]
    )
    demo = report["simulation"]
    if demo:
        lines.extend(
            [
                r"\medskip C5 合成时钟演练（非实测） / Synthetic clock only\par",
                r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}lrrr@{}}",
                r"\toprule",
                r"项目 & 轮数 & 均值（ms/片段） & 样本标准差（ms/片段） \\",
                r"\midrule",
            ]
        )
        for metric, name in zip(timing.WINDOWS, NAMES):
            item = demo["per_clip_ms"][metric]
            lines.append(
                f"{name} & {item['n']} & {item['mean']:.6f} & {item['sd']:.6f}" + r" \\"
            )
        first = demo["rounds"][0]
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular*}\par\smallskip",
                f"各轮均为 {first['batches']} 批，计入 {first['padding']} 个补齐位置的耗时，按 {first['n']:,} 个片段取平均。"
                + r"\par",
                "虚拟刻度只用于核对平均处理耗时的算法，不能推断实时延迟或额外开销。",
            ]
        )
    return "\n".join([*lines, r"\end{table}", ""])


def verify(
    source,
    *,
    receipt_sha256,
    out,
    synthetic_clock=False,
    prediction_seal=None,
    events=None,
    events_sha256=None,
):
    need(not (synthetic_clock and events), "Choose either simulation or replay")
    need(
        (events is None) == (events_sha256 is None),
        "Need events and independent digest together",
    )
    handoff, plan = read_matrix(source, receipt_sha256, prediction_seal)
    demo = event_path = digest = None
    if synthetic_clock or events:
        data = (
            timing.simulate(plan)
            if synthetic_clock
            else checked_json(Path(abspath(events)), events_sha256)
        )
        demo = timing.verify(plan, data)
        event_path = out / "events.json"
        save(event_path, data)
        digest = sha(event_path)
    result = dict(
        schema="atsr.synthetic.table64.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        table64=handoff,
        seal_rechecked=prediction_seal is not None,
        simulation=demo,
        events_sha256=digest,
        plan=plan,
        caption=CAPTION,
        interpretation="平均处理耗时的合成核算，不估计实时延迟或额外开销",
        version=version(
            "utils/experiment/scoring/presentation_timing.py",
            "utils/experiment/scoring/timing_events.py",
            rc.CONFIG,
        ),
    )
    report, table = out / "report.json", out / "table64.tex"
    save(report, result)
    table.write_text(table_source(result), encoding="utf-8")
    return dict(
        report=str(report),
        report_sha256=sha(report),
        table=str(table),
        table_sha256=sha(table),
        events=str(event_path) if event_path else None,
        events_sha256=digest,
        receipt_sha256=receipt_sha256,
        formal_eligible=False,
        measured=False,
        forward_calls=0,
    )


def main():
    def options(parser):
        parser.add_argument("--receipt-sha256", required=True)
        parser.add_argument("--prediction-seal", type=Path)
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--synthetic-clock", action="store_true")
        group.add_argument("--events", type=Path)
        parser.add_argument("--events-sha256")

    return dispatch("--verify-presentation-timing", verify, "synthetic", extra=options)
