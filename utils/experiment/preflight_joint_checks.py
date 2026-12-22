"""F14 受控验封与独立计数。正式规模、合成实算窗和符号记录分列。"""

from collections import Counter
from math import ceil

from utils.io import need
from . import preflight as pf, preflight_pad as pad
from . import preflight_source_volleyball as source
from .preflight_pad_score import _members


def receipts(a, pins):
    """校验各层自己的签收格式，不能拿完整文件散列代替索引、清单或逐份摘要。"""
    for key in (
        "plan",
        "rules",
        "training",
        "series",
        "selection",
        "identity",
        "presentation",
        "timing",
    ):
        need(pf.digest(a[key]) == pins[key], f"F14 damaged {key}")
    need(pf.digest(pf.plan("score")) == pins["plan"], "F01 different current plan")
    pad.fit.verify_calibration(a["calibration"], pins["calibration"])
    n = a["meta"]["sample_size"]
    for split in ("validation", "test"):
        key = split + "_private"
        p, s = split + "_pad", split + "_sor"
        need(
            pf.digest(a[key]["manifest"]) == pins[key] == a[p]["source"]["manifest_pin"]
            and a[p]["calibration_pin"] == pins["calibration"]
            and a[s]["pad_pin"] == pins[p]
            and a[s]["manifest_pin"] == pins[key],
            f"F03–06 different {split} source",
        )
        for item in (p, s):
            need(pad._pin(a[item]) == pins[item], f"F14 damaged {item}")
        request = pad.pairs.pair_request(split, sample_size=n)
        # 逐个回查清单中的观测、真值、token 与已封 PAD 轨迹，缺一即停。
        total = sum(1 for _ in _members(a[p], request, a[key]))
        need(total == len(request["versions"]) * n, f"F03 incomplete {split}")
    for item in ("features", "ticket", "scoring"):
        need(pad._pin(a[item]) == pins[item], f"F14 damaged {item}")
    r, ticket = a["recognition"], a["ticket"]
    need(
        pf.digest({k: v for k, v in r.items() if k != "pieces"}) == pins["recognition"]
        and r["ticket_pin"] == pins["ticket"]
        and r["run_id"] == a["meta"]["run_id"]
        and r["identity_pin"] == pins["identity"]
        and r["sample_size"] == n
        and r["manifest_pin"] == pins["test_private"]
        and r["pad_pin"] == pins["test_pad"]
        and r["sor_pin"] == pins["test_sor"]
        and r["feature_pin"] == pins["features"]
        and all(ticket[k] == r[k] for k in ticket if k != "cases"),
        "F10 different run, inputs or identity",
    )
    pieces = r["pieces"]
    need(
        pieces.keys() == r["pins"].keys() == ticket["cases"].keys(),
        f"F10 missing or extra prediction piece {pieces.keys() ^ r['pins'].keys()}",
    )
    for name, piece in pieces.items():
        need(
            pad._pin(piece) == r["pins"][name]
            and pad._pin(piece["cases"]) == pad._pin(ticket["cases"][name]),
            f"F10 damaged prediction or input {name}",
        )
    need(
        a["scoring"]["recognition_pin"]
        == a["timing"]["recognition_pin"]
        == pins["recognition"]
        == a["presentation"]["provenance"]["F10"]
        and a["presentation"]["provenance"]["F11"] == pins["scoring"]
        and a["presentation"]["rules_pin"] == pins["rules"],
        "F11–13 different recognition, scoring or registration",
    )


def workload(a, figures, clocks):
    w = a["plan"]["workload"]
    n = a["meta"]["sample_size"]
    assigned = set()
    sizes = {}
    for split, videos, size in (
        ("train", 31, 2720),
        ("validation", 8, 773),
        ("test", 16, 1337),
    ):
        members = source.ordered_members(split)
        ids = {v for v, _ in source.roster(split)}
        need(
            len(ids) == videos
            and ids.isdisjoint(assigned)
            and len(set(members)) == len(members) == size,
            f"F02 wrong {split}",
        )
        assigned.update(ids)
        sizes[split] = size
    groups = {}
    for split, cs in (("validation", [3, 4, 5]), ("test", range(1, 15))):
        expected = {("C0", None)} | {(f"C{i}", d) for i in cs for d in (1, 2, 3)}
        rows = a[split + "_private"]["manifest"]["rows"]
        need(
            Counter((r["condition"], r["draw"]) for r in rows)
            == Counter(dict.fromkeys(expected, n)),
            f"F03 wrong {split} groups",
        )
        groups[split] = len(expected)
    records = {k: groups[k] * sizes[k] for k in groups}
    need(
        w["sizes"] == sizes
        and w["input_groups"] == groups
        and w["input_records"] == records
        and not w["special"],
        "F01/F03 full scope must exclude special validation",
    )
    epochs = a["training"]["boundaries"]
    validation = a["series"]["epochs"]
    updates = sum(len(e["batches"]) for e in epochs)
    batches = sum(len(e["batches"]) for e in validation)
    scored = sum(len(e["seal"]["predictions"]) for e in validation)
    ledger = a["selection"]["ledger"]
    first = max(ledger, key=lambda x: x["correct"])["epoch"]
    need(
        len(epochs) == len(validation) == len(ledger) == 65
        and a["training"]["header"]["actual_updates"] == 0
        and updates == w["training"]["updates"] == 65 * (sizes["train"] // 16)
        and batches == w["training"]["validation_batches"] == 65 * ceil(773 / 16)
        and scored == w["training"]["validation_scores"] == 65 * 773
        and first == a["selection"]["epoch"] == a["identity"]["epoch"],
        "F08/F09 inconsistent training events or selection",
    )
    r = a["recognition"]
    pieces = r["pieces"]
    predictions = sum(len(row["scores"]) for row in pieces.values())
    actual = sum(len(row["cases"]) for row in pieces.values())
    # 4.4 的 72 份、4.5 的 43 份，共享 16 份。区间只取 12 项实际引用的两侧。
    need(
        len(pieces) == w["predictions"] == 72 + 43 - 16
        and predictions == w["prediction_records"] == 99 * sizes["test"]
        and actual == r["actual_records"] == 99 * n
        and predictions - actual == r["symbolic_records"]
        and r["calls"] == w["prediction_batches"] == 99 * ceil(1337 / 16),
        "F10 incomplete prediction coverage",
    )
    scoring = a["scoring"]
    intervals = scoring["intervals"]
    paired = {t[side] for c in intervals for t in c["rounds"] for side in ("a", "b")}
    draws, videos = scoring["sampling"]["indices"].shape
    kinds = Counter(row["kind"] for row in figures["items"].values())
    timers = clocks["events"]["batches"]
    windows = sum(len(row["timers"]) for row in timers)
    need(
        len(paired) == len(w["references"]["intervals"]) == 48
        and paired <= pieces.keys()
        and len(intervals) == 4 + 8
        and (draws, videos) == (10000, 16)
        and kinds == {"图": 17, "表": 20}
        and figures["sample_size"] == figures["validation_size"] == n
        and figures["rendered"] is figures["measured"] is clocks["measured"] is False
        and all(v is None for v in clocks["measurements"].values())
        and len(timers) == 3 * ceil(1337 / 16)
        and windows == 4 * len(timers),
        "F11–13 inconsistent coverage or measurement claim",
    )
    return dict(
        validation_groups=groups["validation"],
        test_groups=groups["test"],
        validation_inputs=records["validation"],
        test_inputs=records["test"],
        validation_windows=n * groups["validation"],
        test_windows=n * groups["test"],
        training_batches=updates,
        actual_updates=0,
        validation_batches=batches,
        validation_records=scored,
        selected_epoch=first,
        prediction_pieces=len(pieces),
        prediction_records=predictions,
        actual_records=actual,
        symbolic_records=predictions - actual,
        interval_pieces=len(paired),
        intervals=len(intervals),
        resamples=draws,
        figures=kinds["图"],
        tables=kinds["表"],
        timing_batches=len(timers),
        timing_windows=windows,
    )


def scope(a):
    return dict(
        resources=dict(a["plan"]["workload"]["budget"]),
        unverified=[
            "真实名册、数据及随机流登记",
            "训练、权重重载与真实推理",
            "全规模几何计算、真实精度、耗时和峰值内存",
            "正式出图与论文回填",
        ],
        research_pending=[
            "测试前确认独立随机流、选例与分组规则",
            "区间只解释固定模型的逐项差异，C5 只解释指定配置的批量均摊开销",
            "成员、分母和研究主张如需调整须另行决定",
        ],
        future_approval_order=[
            "冻结协议和设备、精度、容量及访问范围",
            "单独批准真实训练与验证资料核验",
            "单独批准从头训练、验证选模与重载",
            "逐阶段批准输入准备、预测封存、评分与计时",
            "另行审核图表及论文采用范围",
        ],
    )
