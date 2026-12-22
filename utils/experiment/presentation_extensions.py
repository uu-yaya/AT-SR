"""独立扩展登记。只做显示重排和显式撤回，原目录不参与写入。"""

from datetime import datetime
import re

from utils.io import need
from .inputs.build import fingerprint as fp
from .presentation_catalog import catalog

SCHEMA = "atsr.presentation.extension.v1"
FLIPS = "c5-flips"
BASE = "prediction-states"
CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C13"]


def validate_flip(row):
    need(
        row["source"] == BASE
        and row["dependencies"] == [BASE]
        and row["protocol"] == catalog()[BASE]["protocol"]
        and row["kind"] == "图"
        and row["stage"] == "P6"
        and row["group"] == "F"
        and row["rule"] == "PF=101+001，NF=110+010",
        "c5-flips 的表 60 依赖、统计定义或协议不符",
    )
    info = row["analysis"]
    need(
        set(info)
        == {
            "proposed_at",
            "original_plan",
            "rationale",
            "population",
            "seen",
            "selection",
            "grouping",
            "freeze_claim",
        },
        "必须完整登记时间、母集、选取过程和原计划",
    )
    need(
        datetime.fromisoformat(info["proposed_at"]).tzinfo is not None
        and all(type(info[k]) is str and info[k].strip() for k in ("original_plan", "rationale")),
        "缺少带时区的提出时间、原计划或变动理由",
    )
    need(
        info["population"] == CONDITIONS
        and info["freeze_claim"] is False
        and info["grouping"] == "original",
        "新分组、新筛选不能复用原冻结证明",
    )
    seen = info["seen"]
    need(
        isinstance(seen, list) and all(type(s) is str and s.strip() for s in seen),
        "已看过的结果需要完整记录",
    )
    if info["selection"] == "fixed-c5":
        need(not seen and row["design"] == "派生展示", "固定 C5 的事前声明与已看结果冲突")
    else:
        need(
            info["selection"] == "best-net" and BASE in seen and row["design"] == "事后探索",
            "事后择优必须披露表 60 及事后探索性质",
        )
    style = row["style"]
    need(
        set(style) == {"pf", "nf", "precision"}
        and type(style["precision"]) is int
        and 0 <= style["precision"] <= 6
        and all(re.fullmatch("#[a-fA-F0-9]{6}", style[k]) for k in ("pf", "nf"))
        and style["pf"].lower() != style["nf"].lower(),
        "配色或显示精度错误",
    )


def release(spec):
    need(isinstance(spec, dict), "扩展登记须为对象")
    modern = "schema" in spec
    allowed = {"additions", "numbers"}
    base = catalog()
    if modern:
        allowed.update(("schema", "base_sha256", "disabled", "order"))
        need(
            spec["schema"] == SCHEMA and spec["base_sha256"] == fp(base),
            "扩展登记版本或原 37 项摘要不符",
        )
    need(set(spec) <= allowed, "扩展登记包含未知字段")
    add = spec.get("additions", [])
    numbers = spec.get("numbers", {})
    need(type(add) is list and type(numbers) is dict, "扩展登记格式错误")
    entries = catalog(add, numbers)
    ids = {r["id"] for r in add}
    need(not ids.intersection({"impact", "replay"}), "扩展标识与内置操作冲突")
    for new in add:
        need(
            not (
                {"formal", "formal_eligible", "code", "freeze_claim", "mode", "scope"} & new.keys()
            ),
            "扩展登记不得声明正式结果或复用证明",
        )
    if FLIPS in ids:
        item = next(new for new in add if new["id"] == FLIPS)
        need(
            set(item)
            == set(base[BASE]).difference({"reference", "locator", "output"})
            | {"style", "analysis"},
            "c5-flips 登记缺字段或混入其他筛选",
        )
        need(modern, "新增翻转图需要带基线摘要的版本化声明")
        validate_flip(entries[FLIPS])
    disabled = spec.get("disabled", [])
    order = spec.get("order", [])
    for seq, allowed_ids in ((disabled, ids), (order, set(entries))):
        need(
            type(seq) is list and len(set(seq)) == len(seq) and set(seq) <= allowed_ids,
            "撤回或重排包含重复、越界标识",
        )
    ordered = {uid: entries[uid] for uid in [*order, *entries] if uid not in disabled}
    need(all(uid in ordered for uid in base), "不得移除原登记")
    return ordered, dict(
        schema=SCHEMA,
        base_sha256=fp(base),
        base_order_sha256=fp(list(base)),
        active_sha256=fp(ordered),
        order=list(ordered),
        disabled=disabled,
        additions=sorted(ids),
        proposal=spec,
    )
