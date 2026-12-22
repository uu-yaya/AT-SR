"""F11。先验 F10 的实际范围，再绑定 F02 标签和 F03 小样本。只读离线评分。"""

from copy import deepcopy
import numpy as np

from utils.io import need, sha
from . import preflight_recognition as rec, preflight_source_volleyball as source
from . import preflight_scoring_tables as tables, preflight_scoring_cases as cases
from .preflight import digest
from .preflight_pad import _pin
from .preflight_sources import synthetic_private


def _version():
    return digest(
        [
            sha(p)
            for p in (
                __file__,
                tables.__file__,
                cases.__file__,
                tables.bootstrap.__file__,
                tables.metrics.__file__,
                source.__file__,
                cases.fv.__file__,
                cases.pairs.__file__,
                tables.ROOT / "utils/experiment/preflight_pad_score.py",
                tables.ROOT / "utils/readers/anatomy.py",
            )
        ]
    )


def _labels(doc, loader):
    labels = loader("test")
    need(
        type(labels) is list and all(type(row) is dict for row in labels),
        "Wrong label material",
    )
    labels = [dict(row) for row in labels]
    source.check(labels, "test", "labels")
    need(
        [row["member"] for row in labels] == doc["members"], "Wrong ordered F02 labels"
    )
    return np.array([row["label"] for row in labels])


def _references(doc, report):
    # 共享顺序中的第 i 项在两侧始终对应同一个成员。摘要同时绑定逐件输入和实际得分。
    links = {
        name: dict(
            input_id=p["input_id"],
            inputs_sha256=digest(p["inputs"]),
            scores_sha256=_pin(p["scores"]),
            upstream_sha256=p["upstream_sha256"],
        )
        for name, p in doc["pieces"].items()
    }
    for table in ("table59b", "table62"):
        for row in report[table]:
            for t in row["rounds"]:
                a, b = links[t["a"]], links[t["b"]]
                need(a["input_id"] == b["input_id"], "Different paired input sources")
                t["references"] = dict(
                    n=len(doc["members"]),
                    members_sha256=doc["members_sha256"],
                    a=a,
                    b=b,
                )


def _build(doc, load_labels, load_private):
    only = load_private is None
    y = _labels(doc, load_labels)
    pred = {k: p["scores"].argmax(1) for k, p in doc["pieces"].items()}
    roster = [list(k) for k in source.roster("test")]
    videos = [k[0] for k in roster]
    cfg = tables.config()
    report = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        version=_version(),
        forward_calls=0,
        scope="intervals" if only else "all",
        recognition_pin=doc["seal_sha256"],
        manifest_pin=doc["manifest_pin"],
        feature_pin=doc["feature_pin"],
        identity_pin=doc["identity_pin"],
        sample_size=doc["sample_size"],
        members=doc["members"],
        roster=roster,
        labels=y.tolist(),
        predictions={k: p.tolist() for k, p in pred.items()},
        **tables.paired_tables(y, pred, videos, cfg, only),
    )
    _references(doc, report)
    if not only:
        report.update(cases.details(doc, load_private(), report, y, pred))
    report.update(tables.intervals(y, pred, videos, report, cfg))
    return report, _pin(report)


def score_recognition(seal, pin, load_private, *, load_labels=synthetic_private):
    """全量验封后读取 1,337 个合成标签及 F03 实算窗，返回报告与独立保留的摘要。"""
    doc = rec.verify_recognition(seal, pin)
    need(callable(load_private), "Missing F03 loader")
    return _build(doc, load_labels, load_private)


def score_intervals(seal, pin, *, load_labels=synthetic_private):
    """只投影 48 份，独立复核 12 项逐项区间，不接触坐标评分真值。"""
    return _build(
        rec.verify_recognition(seal, pin, scope="intervals"), load_labels, None
    )


def verify_scoring(
    report,
    pin,
    seal,
    recognition_pin,
    load_private=None,
    *,
    load_labels=synthetic_private,
):
    """校验外置摘要和同版 F10。传入私有回调时重建全表，区间投影始终独立重算。"""
    need(
        type(report) is dict and type(pin) is str and _pin(report) == pin,
        "Damaged F11 scoring receipt",
    )
    current = deepcopy(report)
    scope = current["scope"]
    need(
        scope in ("all", "intervals")
        and current["version"] == _version()
        and current["recognition_pin"] == recognition_pin
        and current["formal_eligible"] is False
        and current["mode"] == "synthetic-Verify"
        and current["forward_calls"] == 0,
        "Different scoring source or version",
    )
    doc = rec.verify_recognition(seal, recognition_pin, scope=scope)
    need(
        all(
            doc[k] == current[k]
            for k in (
                "members",
                "manifest_pin",
                "feature_pin",
                "identity_pin",
                "sample_size",
            )
        ),
        "Mismatched F10 source",
    )
    if scope == "all" and load_private is None:
        need(
            current["roster"] == [list(k) for k in source.roster("test")]
            and current["labels"] == _labels(doc, load_labels).tolist()
            and current["predictions"]
            == {k: p["scores"].argmax(1).tolist() for k, p in doc["pieces"].items()},
            "Different labels or decisions",
        )
        # 此路径只消费已封实算窗的签收值。三轮表和区间从原判定重算。
        y = np.array(current["labels"])
        pred = {k: np.array(v) for k, v in current["predictions"].items()}
        videos = [v for v, _ in source.roster("test")]
        cfg = tables.config()
        baseline = tables.paired_tables(y, pred, videos, cfg, False)
        _references(doc, baseline)
        expected = tables.intervals(y, pred, videos, baseline, cfg)
        for k, v in expected.items():
            need(_pin(current[k]) == _pin(v), "Wrong resampling, interval or direction")
        for k in (
            "table59a",
            "table60",
            "figure17",
            "table61",
            "metrics",
            "sampling_compare",
            "auxiliary",
        ):
            need(digest(current[k]) == digest(baseline[k]), "Wrong table or membership")
        for k in ("table59b", "table62"):
            for row, expected_row in zip(current[k], baseline[k], strict=True):
                need(
                    digest({t: v for t, v in row.items() if t != "rounds"})
                    == digest({t: v for t, v in expected_row.items() if t != "rounds"}),
                    "Wrong pair",
                )
                for t, x in zip(row["rounds"], expected_row["rounds"], strict=True):
                    public = {field: t[field] for field in x}
                    public["indices"] = {
                        field: t["indices"][field] for field in x["indices"]
                    }
                    need(digest(public) == digest(x), "Wrong paired counts")
        return current
    rebuilt, key = _build(doc, load_labels, load_private if scope == "all" else None)
    need(key == pin, "Mismatched decisions, denominators or interval direction")
    return rebuilt
