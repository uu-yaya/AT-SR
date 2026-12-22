"""P7 只读影响预览。边从每个产物指向它实际使用的证据，区分重算和文字复核。"""

from utils.io import need, save, sha
from . import recognition_contract as rc
from .inputs.build import fingerprint as fp
from .presentation_catalog import catalog
from .presentation_extensions import BASE, FLIPS, release

# 局部统计的计算层。完整表中未受影响的分支可以单独沿用。
LOCAL = {
    "training-tail": "motion-tail",
    "joint-weights": "weight-stability",
    "C4-C13": "joint-sampling",
    "PAD": "detection-transitions detection-examples pad-ablation threshold-transfer threshold-policies amplitude-endpoints endpoint-detection",
    "BLCE": "interpolation-errors interpolation-examples",
    "structural-evidence": "candidate-evidence candidate-density",
    "SCG决策": "added-evidence gate-sweep gate-thresholds no-evidence",
    "writeback": "writeback-effect offset-states selection-quality equal-budget",
    "OFMR": "fill-overall fill-modified offset-endpoints",
    "RMFM": "remaining-points dependent-components residual-error",
}
REQUESTS = {
    "recognition-main": ["59a"],
    "recognition-controls": ["59b", "C1/Mask-Only", "C2/Mask-Only", "C0/Naive-Rep"],
    "recognition-ablation": ["62"],
    "module-scope": ["62"],
    "confusion-c5": ["17"],
    BASE: ["60"],
    "endpoint-predictions": ["18b"],
    "repair-predictions": ["59a/C5", "59a/C6"],
    "missing-examples": ["59a/C2", "C2/Mask-Only", "62/C14/RMFM"],
}
RULES = {
    "color": ("配色", "仅重绘所选图或表，保留有序成员及未舍入统计。"),
    "precision": ("显示精度", "只格式化显示值，复核尾数、题注及正文读数。"),
    "number": ("编号", "仅重新排版并核对首引和交叉引用。"),
    "denominator": (
        "C5 翻转分母",
        "从同版表 60 的有序片段重算 C5 净差率，复核资格集合、分母及解释。不得拿三轮累计数替代逐轮分母。",
    ),
    "resampling": (
        "共同视频重采样",
        "重建相同 16 个视频的 10,000 次共同索引，联查 12 对区间和 24 个端点。保留逐片段预测及无区间读数。",
    ),
    "scg": (
        "SCG",
        "固定检测、候选和证据，重新决策、写回并追查使用写回的输入。保留全部写回和不使用 SCG 的分支。",
    ),
    "model": (
        "模型准入",
        "网络或识别权重变动须重新核验模型准入和每一份预测。保留局部统计、输入及共同抽样索引。",
    ),
    "weights": (
        "joint-weights",
        "关节采样权重改变，复核加权偏移及 C4 对 C13。候选池、计划数、随机源不变时保留均匀 C13。",
    ),
    "common-input": (
        "共同输入",
        "共同输入或候选池变动须追到训练统计、冻结依据、片段及 C13，不能仅替换加权侧。",
    ),
    "split": ("划分", "成员或视频划分变动须重新核实输入、训练、准入、冻结与视频索引。"),
    "grouping": ("分组证明", "更换分组需要新成员映射、依据与冻结证明，不能复用原冻结证明。"),
    "filter": ("筛选证明", "更换筛选需要新母集与选例记录，不能复用原冻结证明。"),
}


def graph(entries):
    deps = {
        "共同输入": ["划分"],
        "training-tail": ["共同输入"],
        "joint-weights": ["training-tail"],
        "冻结依据": ["training-tail"],
        "C13": ["共同输入"],
        "加权偏移": ["共同输入", "joint-weights"],
        "C4-C13": ["加权偏移", "C13"],
        "PAD": ["冻结依据", "加权偏移"],
        "BLCE": ["PAD"],
        "structural-evidence": ["BLCE"],
        "SCG": [],
        "SCG决策": ["structural-evidence", "SCG"],
        "全部写回": ["BLCE"],
        "writeback": ["SCG决策"],
        "OFMR": ["writeback"],
        "RMFM": ["OFMR"],
        "模型准入": ["共同输入"],
        "共同视频重采样": ["划分"],
    }
    # 将共享处理过程展开到条件，避免加权侧使 C13 的预测错误失效。
    pieces = rc.expand(["all"])
    for key, piece in pieces.items():
        c, method = piece["condition"], piece["method"]
        raw = "C13" if c == "C13" else "加权偏移" if 3 <= int(c[1:]) <= 12 else "共同输入"
        inputs = [raw]
        if method in (rc.FULL, "w/o ITRC", "w/o OFMR", "w/o RMFM"):
            deps["写回/" + key] = [raw, "SCG", "冻结依据"]
            inputs = ["写回/" + key]
        elif method == "w/o SCG":
            inputs.append("冻结依据")
        deps["输入/" + key] = inputs
        deps["预测/" + key] = ["模型准入", "输入/" + key]
    for node, slugs in LOCAL.items():
        for uid in slugs.split():
            deps["统计/" + uid] = [node]
    for uid, request in REQUESTS.items():
        deps["统计/" + uid] = ["预测/" + name for name in rc.expand(request)]
    deps["统计/recognition-main"].append("C4-C13")
    for idx, (c, method) in enumerate(rc.comparisons(rc.config())):
        uid = "recognition-controls" if idx < 4 else "recognition-ablation"
        name = f"区间/{uid}/{c}/{method}"
        deps[name] = [
            "共同视频重采样",
            *[f"预测/{rc.name(m, c, d)}" for m in (method, rc.FULL) for d in (1, 2, 3)],
        ]
        deps.setdefault("区间汇总/" + uid, []).append(name)
    target = FLIPS if FLIPS in entries else BASE
    if FLIPS in entries:
        deps["统计/" + FLIPS] = ["翻转成员/C5", "统计/" + BASE]
        deps["翻转成员/C5"] = ["预测/" + name for name in rc.expand(["17"])]
    deps["统计/" + target].extend(["C5 翻转分母", "分组证明", "筛选证明"])
    need(all("统计/" + uid in deps for uid in catalog()), "原登记存在未追踪的依赖")
    for uid in entries:
        if "统计/" + uid not in deps:
            continue
        deps["显示/" + uid] = ["统计/" + uid]
        if "区间汇总/" + uid in deps:
            deps["显示/" + uid].append("区间汇总/" + uid)
        if uid in (
            "missing-examples",
            "interpolation-examples",
            "detection-examples",
            "candidate-density",
            "repair-predictions",
        ):
            deps["选例/" + uid] = ["统计/" + uid]
            deps["显示/" + uid].append("选例/" + uid)
        deps["引用/" + uid] = ["显示/" + uid]
    deps["显示/" + target].extend(["配色", "显示精度"])
    deps["引用/" + target].append("编号")
    return deps


def trace(entries, deps, change):
    need(change in RULES, f"未知变更 {change}")
    root, reason = RULES[change]
    paths = {root: [root]}
    for _ in range(len(deps)):
        old = len(paths)
        for node, parents in deps.items():
            for parent in parents:
                if parent in paths and node not in paths:
                    paths[node] = [*paths[parent], node]
                    break
        if old == len(paths):
            break
    direct = sorted(n for n, v in paths.items() if len(v) == 2)
    indirect = sorted(n for n, v in paths.items() if len(v) > 2)
    affected = [uid for uid in entries if "引用/" + uid in paths]
    unresolved = [uid for uid in entries if "统计/" + uid not in deps]
    keep = [uid for uid in entries if uid not in affected + unresolved]
    retained = sorted(set(deps).difference(paths))
    return dict(
        change=change,
        earliest=root,
        reason=reason,
        direct=direct,
        indirect=indirect,
        paths=paths,
        retained=retained,
        affected=affected,
        retained_items=keep,
        missing_dependencies=unresolved,
        intervals=[n for n in paths if n.startswith("区间/")],
        references={uid: entries[uid]["reference"] for uid in affected},
        freeze_reusable=False
        if change in ("grouping", "filter", "split", "common-input", "weights")
        else None,
    )


def compare_tables(first, second):
    """比较统计身份，允许同一明细独立搬迁、重新签收。"""
    a, b = first[1], second[1]
    changed = [
        f"source.{k}"
        for k in sorted(set(a["source"]) | set(b["source"]))
        if fp(a["source"].get(k)) != fp(b["source"].get(k))
    ]
    for field in ("members", "roster", "labels", "assignment", "pieces", "cases", "table60"):
        if fp(a[field]) != fp(b[field]):
            changed.append(field)
    if not changed and first[0]["detail_sha256"] != second[0]["detail_sha256"]:
        changed.append("detail_sha256")
    return dict(
        reusable=not changed,
        differences=changed,
        same_counts=all(
            x["pf"] == y["pf"] and x["nf"] == y["nf"]
            for x, y in zip(first[2], second[2], strict=True)
        ),
        first=first[0]["detail_sha256"],
        second=second[0]["detail_sha256"],
    )


def preview(
    out,
    query,
    receipt=None,
    receipt_sha256=None,
    seal=None,
    binding=None,
    panel=None,
    extension_spec=None,
    change=None,
    compare=None,
    compare_sha256=None,
):
    from .scoring.presentation_flips import read_table

    need(seal is None and binding is None and panel is None, "impact 不接受封存或子图参数")
    need(
        (receipt is None) == (receipt_sha256 is None)
        and (compare is None) == (compare_sha256 is None)
        and (compare is None or receipt is not None),
        "每份表 60 签收都须配独立摘要，比较须同时提供两份",
    )
    entries, registration = release({} if extension_spec is None else extension_spec)
    selected = list(RULES) if change in (None, ["all"]) else change
    need(len(selected) == len(set(selected)) and selected, "变更重复或为空")
    deps = graph(entries)
    result = dict(
        schema="atsr.presentation.impact.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        plan_only=True,
        automatic_recompute=False,
        registration=registration,
        dependencies=deps,
        changes=[trace(entries, deps, k) for k in selected],
        evidence="未提供表 60 签收和摘要，仅列条件依赖，未核准复用",
    )
    blocked = []
    if receipt is not None:
        first = read_table(receipt, receipt_sha256)
        result.update(evidence="已核验表 60 签收与逐片段明细，其他依赖仅为预览", source=first[0])
        if compare is not None:
            match = compare_tables(first, read_table(compare, compare_sha256))
            result.update(comparison=match)
            if not match["reusable"]:
                blocked = [BASE, *([FLIPS] if FLIPS in entries else [])]
    save(out / "impact.json", result)
    row = dict(
        id=query,
        status="failed" if blocked else "checked",
        result=dict(files={"impact.json": sha(out / "impact.json")}),
    )
    if blocked:
        row["error"] = "表 60 不可复用，身份差异 " + ", ".join(result["comparison"]["differences"])
    index = dict(
        schema="atsr.presentation.index.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        query=query,
        items=[row],
        complete=not blocked,
    )
    save(out / "index.json", index)
    return dict(
        index="index.json",
        index_sha256=sha(out / "index.json"),
        selected=1,
        blocked=blocked,
        exported=[] if blocked else [query],
    )
