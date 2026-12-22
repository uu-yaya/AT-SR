"""只读 P6 合成归档。沿评分回执的摘要验封，不导入识别模型或评分入口。"""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np

from utils.io import need
from .. import recognition_contract as rc, recognition_execution
from ..inputs.build import fingerprint as fp
from ..inputs.manifests import content
from ..pad_contract import ROOT, checked_bytes, key

DEDICATED = "--score-59a"
MATRIX = "--score-recognition-matrix"
SCHEMA = {
    DEDICATED: "atsr.recognition.synthetic.59a.v1",
    MATRIX: "atsr.recognition.synthetic.comparison.v1",
}
# 已审核 P6 工程版本。只固定代码及协议，运行身份、成员、预测和结果由独立回执锁定。
# 专用入口保留 #101 和 #113 两版评分代码。后端版本另对照当次运行环境。
SCORERS = {
    DEDICATED: {
        "35a0e92bd7ad7129d642eb2563a77f399a9e6ae8ab6c931c04f465cb9164ae3d",
        "bd81679a731209a665879e331380e5e5384aa00533967071630bca5428784595",
    },
    MATRIX: {"480a5e5dd2eebc7421ffe42cfae2dc8d5b5c746b877ca2b2f7b921dbee701c5c"},
}
PREDICTORS = {
    DEDICATED: "79549515e982100b8b1f12034b2454d9351524e8f2e875da362df03e7de08466",
    MATRIX: "8e1e8569d2270d7059a9db788c5ed23e01f32f5cfe037eb49e15def7b1fbd3f5",
}
PROFILE_SHA = "2a005581665c739ebfaff13075c39c09c98995f358eca37e81ee7288ccfb19c5"
OBSERVABLE = (
    "xy",
    "observed",
    "occupied",
    "persons",
    "joints",
    "frames",
    "anchor",
    "ball_frames",
    "ball",
)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "重复的 JSON 字段或成员标识")
    return obj


def document(path, digest):
    return json.loads(
        checked_bytes(Path(os.path.abspath(path)), key(digest)), object_pairs_hook=unique
    )


def wire_sha(obj):
    # 与 utils.io.save 的 P6 登记编码一致。避免经预测模块引入外部模型。
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    return sha256((text + "\n").encode()).hexdigest()


def option(args, name):
    values = [
        arg.partition("=")[2] if "=" in arg else args[i + 1]
        for i, arg in enumerate(args)
        if arg.partition("=")[0] == name
    ]
    need(len(values) == 1, f"评分回执命令缺失或重复 {name}")
    return values[0]


def sibling(receipt, recorded, filename):
    # 原绝对路径不授权读取。只取同一归档内的运行 ID，显式搬迁路径优先。
    run = Path(recorded).parent.name
    need(run not in ("", ".", ".."), f"请指定 {filename} 的实际位置")
    return receipt.parent.parent / run / filename


def matrix_chain(receipt, run, report, seal):
    digest = run["chain_sha256"]
    need(report["chain_sha256"] == digest, "联合评分链摘要不一致")
    chain = document(receipt.with_name("chain.json"), digest)
    level = chain["levels"][0]
    prediction = recognition_execution.receipt(
        seal, level["seal"], report["seal_sha256"], report["grant_sha256"]
    )
    recognition_execution.check(seal)
    need(
        chain["schema"] == "atsr.verify.chain.v1"
        and len(chain["levels"]) == len(chain["receipt_sha256"]) == run["levels"]
        and option(run["command"], "--receipt-sha256") == chain["receipt_sha256"][0]
        and all(
            wire_sha(v) == pin
            for v, pin in zip(chain["levels"], chain["receipt_sha256"], strict=True)
        )
        and level["ok"] is True
        and level["scope"] == "synthetic"
        and level["mode"] == "Verify"
        and level["formal"] is False
        and fp(prediction) == fp({k: level[k] for k in prediction})
        and fp(level["command"]) == seal["execution"]["command"]
        and fp(level["environment"]) == seal["execution"]["environment"],
        "预测执行记录与联合评分不一致",
    )
    for field in ("assignment", "members"):
        need(
            fp(chain[field]) == fp(report[field]) == fp(seal["ticket"][field]),
            f"联合归档成员顺序或模板错误 {field}",
        )
    need(fp(report["roster"]) == fp(rc.roster()), "联合归档视频或片段顺序错误")
    return chain


def selection(plan, names):
    """名称只筛选需要验封的文件。完整归档的注册范围仍按入口核对。"""
    requested = list(rc.expand(["59a"])) if names is None else list(names)
    need(requested and len(set(requested)) == len(requested), "预测份为空或重复")
    missing = set(requested) - plan.keys()
    need(not missing, f"归档未登记预测份 {sorted(missing)}")
    return {k: plan[k] for k in sorted(requested)}


def open_archive(receipt, digest, seal=None, binding=None, *, names=None):
    run = document(receipt, digest)
    entry = run["entry"]
    need(
        entry in SCHEMA
        and run["schema"] == "atsr.mpgcn.verify.v1"
        and run["scope"] == "synthetic"
        and run["ok"] is True
        and run["mode"] == "Verify"
        and run["formal"] is False
        and run["formal_eligible"] is False
        and run["forward_calls"] == 0,
        "只接受已通过的合成 P6 Verify 评分回执",
    )
    joint = entry == MATRIX
    plan = rc.expand(["all" if joint else "59a"])
    selected = selection(plan, names)
    need(
        run["pieces"] == len(plan)
        and run["members"] == len(plan) * len(rc.tokens())
        and Path(run["report"]).name == "report.json",
        "非完整 P6 评分回执",
    )
    report = document(receipt.with_name("report.json"), run["report_sha256"])
    need(
        report["schema"] == SCHEMA[entry]
        and report["mode"] == "synthetic-Verify"
        and report["formal_eligible"] is False
        and report.get("formal", False) is False
        and fp(report["version"]) in SCORERS[entry],
        "评分性质或代码版本错误",
    )
    need(report["classes"] == list(rc.CLASSES), "类别顺序错误")
    need(
        report["records"].keys() == report["metrics"].keys() == plan.keys(),
        "评分归档缺少或多出预测份",
    )
    args = run["command"]
    sealed = seal or sibling(receipt, option(args, entry), "seal.json")
    private = binding or sibling(receipt, option(args, "--binding"), "binding.json")
    pins = run["intervals"] if joint else run
    for k in ("seal_sha256", "grant_sha256"):
        need(key(pins[k]) == report[k], f"评分回执与报告不一致 {k}")
        if not joint:
            need(option(args, "--" + k.replace("_", "-")) == pins[k], f"命令摘要不一致 {k}")
    doc = document(sealed, report["seal_sha256"])
    grant, ticket = doc["grant"], doc["ticket"]
    version = doc["version"]
    network = version["network"].copy()
    backend = network.pop("backend")
    need(
        fp(dict(version, network=network)) == PREDICTORS[entry]
        and backend["device"] == "cpu"
        and backend["dtype"] == "float32"
        and backend["threads"] == 1
        and all(backend[k] == run["environment"][k] for k in ("python", "numpy", "torch")),
        "预测协议、版本或后端不一致",
    )
    need(
        wire_sha(grant) == report["grant_sha256"]
        and wire_sha(ticket) == grant["ticket_sha256"]
        and grant["schema"] == ticket["schema"] == SCHEMA[entry]
        and ticket["mode"] == "synthetic-Verify"
        and ticket["model"] == doc["before"] == doc["after"]
        and set(ticket["model"]) == {"parameters", "buffers"}
        and all(key(v) for v in ticket["model"].values()),
        "授权、票据或模型身份不符",
    )
    profile = json.loads(
        checked_bytes(ROOT / "config/volleyball/recognition-59a.json", PROFILE_SHA)
    )
    templates = len(profile["templates"])
    need(
        ticket["members"] == list(rc.tokens())
        and fp(ticket["assignment"]) == fp([i % templates for i in range(len(rc.tokens()))])
        and ticket["jobs"].keys() == {fp(name) for name in plan},
        "票据成员、模板或方案有误",
    )
    if joint:
        need(
            report["binding_sha256"] == grant["binding_sha256"] == pins["binding_sha256"],
            "联合归档标签绑定错误",
        )
        chain = matrix_chain(receipt, run, report, doc)
    else:
        need(run["conditions"] == rc.config()["table59a"], "专用归档条件错误")
        chain = None
    pieces, cases = sealed_scores(doc, sealed.parent, chain, report, selected)
    # 完成公开预测核对后才按已锁定的绑定关联标签。
    truth = document(private, grant["binding_sha256"])
    base = truth["base"] if joint else truth
    need(
        truth["ticket_sha256"] == grant["ticket_sha256"]
        and truth["proof"] == fp(report["proof"])
        and base["protocol"] == profile
        and base["conditions"] == rc.config()["table59a"],
        "评分依据与抽样、标签绑定不符",
    )
    verify_jobs(ticket, base, plan, truth.get("c14"))
    keys = {r["token"]: r for r in truth["members"]}
    need(
        len(keys) == len(truth["members"]) and keys.keys() == set(rc.tokens()),
        "缺少、重复或多出片段",
    )
    if not joint:
        need(fp(keys) == fp(report["members"]), "专用报告成员或标签错误")
    labels = []
    for token, member in zip(rc.tokens(), rc.roster(), strict=True):
        row = keys[token]
        y = row["label"]
        need(
            fp(row["key"]) == token and type(y) is int and 0 <= y < len(rc.CLASSES),
            f"成员身份或标签错误 {member}",
        )
        labels.append(y)
    source = dict(
        entry=entry,
        receipt_sha256=digest,
        report_sha256=run["report_sha256"],
        seal_sha256=report["seal_sha256"],
        grant=grant,
        model=ticket["model"],
        profile_sha256=PROFILE_SHA,
        config_sha256=rc.CONFIG_SHA,
        chain_sha256=run.get("chain_sha256"),
        version=version,
        scoring=report["version"],
        protocol=profile,
        proof_sha256=truth["proof"],
    )
    return report, dict(
        source=source, labels=labels, assignment=ticket["assignment"], pieces=pieces, cases=cases
    )


def verify_jobs(ticket, base, plan, c14):
    # C14 单独登记整窗缺失。模板身份在缺失清单中，不在普通条件的窗口行中。
    for name, p in plan.items():
        c, draw = p["condition"], p["draw"]
        windows = c14["windows"] if c == "C14" else base["windows"]
        rows = windows[c if draw is None else f"{c}/{draw}"]
        need(len(rows) == len(base["protocol"]["templates"]), f"模板数量错误 {name}")
        weight = fp(base["weights"]) if c in ("C3", "C4", "C5", "C6", "C7") else None
        for i, r in enumerate(rows):
            identity = r
            if c == "C14":
                identity = c14["records"][r["miss_id"]]
                need(
                    identity["miss_id"]
                    == r["miss_id"]
                    == fp({k: v for k, v in identity.items() if k != "miss_id"})
                    and identity["source_id"] == r["source_id"],
                    f"整窗缺失登记错误 {name}/{i}",
                )
            need(
                r["condition"] == c
                and r["draw"] == identity["draw"] == draw
                and identity["video"] == i
                and identity["split"] == rc.SPLIT
                and identity["synthetic"] is True
                and r["source_id"] == base["windows"]["C0"][i]["sample"]
                and r.get("weight_sha256") == weight,
                f"扰动身份或抽样权重错误 {name}/{i}",
            )
        job = dict(
            method=p["method"],
            inputs=[r["sample"] for r in rows],
            source=fp(rows),
            basis=fp([SCHEMA[DEDICATED], weight]),
        )
        need(fp(job) == fp(ticket["jobs"][fp(name)]), f"条件、轮次或模板调换 {name}")


def check_npz(path, row):
    raw = checked_bytes(Path(os.path.abspath(path)), row["file"])
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        need(len(data.files) == len(set(data.files)), "重复的 NPZ 数组")
        scores = data["logits"]
        need(
            scores.shape == (len(rc.CLASSES),)
            and scores.dtype == np.float32
            and np.isfinite(scores).all()
            and fp(scores.tolist()) == fp(row["scores"])
            and type(row["prediction"]) is int
            and int(scores.argmax()) == row["prediction"],
            "八类得分或预测类别不符",
        )
        need(content(data["features"]) == row["tensor"], "入网张量摘要错误")
        observed = {k: int(data[k]) if k == "anchor" else content(data[k]) for k in OBSERVABLE}
        need(fp(observed) == row["input"], "观测身份错误")


def sealed_scores(doc, directory, chain, report, selected):
    pieces, uses = {}, defaultdict(list)
    for name, p in selected.items():
        job = doc["ticket"]["jobs"][fp(name)]
        ids = [fp([p["method"], sid, job["basis"]]) for sid in job["inputs"]]
        if chain:
            need(ids == chain["pieces"][name], f"联合归档模板顺序错误 {name}")
        for i, ident in enumerate(ids):
            uses[ident].append(f"{name}/{i}")
            row = doc["cases"][ident]
            need(
                row["method"] == p["method"] and row["input"] == job["inputs"][i],
                f"预测身份不符 {name}/{i}",
            )
        pieces[name] = ids
    all_cases = {
        fp([job["method"], sid, job["basis"]])
        for job in doc["ticket"]["jobs"].values()
        for sid in job["inputs"]
    }
    need(
        all_cases == doc["cases"].keys()
        and sorted(all_cases) == sorted(doc["computed"] + doc["reused"]),
        "缺少、重复或多出封存件",
    )
    if chain:
        need(
            all_cases == report["scores_by_case"].keys() == chain["owners"].keys(),
            "联合归档得分缺失或多出",
        )
    cases = {}
    for ident, links in uses.items():
        row = doc["cases"][ident]
        try:
            if chain:
                need(
                    fp(row["scores"]) == fp(report["scores_by_case"][ident])
                    and chain["owners"][ident]["call"] == row["call"],
                    "得分或调用来源错误",
                )
            check_npz(directory / (ident + ".npz"), row)
        except (OSError, KeyError, ValueError, TypeError, BadZipFile, EOFError, zlib.error) as exc:
            raise ValueError(f"封存件 {ident}，受影响的方案/模板 {links}，{exc}") from exc
        cases[ident] = {
            k: row[k] for k in ("input", "method", "file", "call", "prediction", "scores")
        }
    return pieces, cases
