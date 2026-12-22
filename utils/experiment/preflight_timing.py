"""F13。按 F10 完整方案的 C5 三轮交接，用 P6 假时钟核对四个独立计时窗。"""

from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

from utils.io import need, sha
from . import preflight_recognition as recognition
from .preflight import digest
from .preflight_source_volleyball import ordered_members
from .scoring import timing_events


def _plan(seal, pin):
    # F10 先验受控摘要、符号身份及三份实际输入。只将匿名名册与来源标识交给时钟。
    plan = recognition.timing_plan(seal, pin)
    members = list(ordered_members("test"))
    need(len(members) == len(set(members)) == 1337, "Invalid synthetic test roster")
    rounds = []
    for draw in (1, 2, 3):
        key = f"AT-SR:C5:{draw}"
        piece = seal["pieces"][key]
        need(
            (piece["method"], piece["condition"], piece["draw"])
            == ("AT-SR", "C5", draw)
            and piece["identity_pin"] == seal["identity_pin"]
            and piece["members_sha256"] == digest(members),
            "Different C5 method, identity or ordered members",
        )
        rounds.append(
            dict(piece=key, draw=draw, input_id=piece["input_id"], members=members)
        )
    expected = dict(
        batch_size=16, rounds=rounds, identity_pin=seal["identity_pin"], seal_sha256=pin
    )
    need(
        digest(plan) == digest(expected) and len({r["input_id"] for r in rounds}) == 3,
        "Invalid C5 handoff",
    )
    return plan


def _check_summary(plan, result):
    # P6 已核原始事件和独立起止读数。再用固定批量和实际成员数核算 F13 分母。
    for source, row in zip(plan["rounds"], result["rounds"], strict=True):
        n = len(source["members"])
        need(
            (row["piece"], row["draw"]) == (source["piece"], source["draw"])
            and row["n"] == n
            and row["batches"] == 84
            and row["padding"] == 7
            and row["last_batch"] == {"real": 9, "padding": 7},
            "Wrong C5 batch coverage or padding",
        )
        totals = row["total_ns"]
        # 本版脚本每窗末同步为 500 个刻度，全程比三次分段少两次。
        split = sum(totals[s + "_ms"] for s in timing_events.STEPS)
        need(
            split - totals["end_to_end_ms"] == 84 * 2 * 500
            and all(
                row["per_clip_ms"][metric] == totals[metric] / (n * 1_000_000)
                for metric in timing_events.WINDOWS
            ),
            "Expected independent whole window and unpadded denominator",
        )
    for metric in timing_events.WINDOWS:
        values = [r["per_clip_ms"][metric] for r in result["rounds"]]
        need(
            result["per_clip_ms"][metric]
            == dict(mean=mean(values), sd=stdev(values), n=3),
            "Wrong three-draw mean or sample standard deviation",
        )


def _assemble(plan, events):
    simulation = timing_events.verify(plan, events)
    _check_summary(plan, simulation)
    return dict(
        schema="atsr.preflight.synthetic.timing.v1",
        version=digest(
            [
                sha(Path(__file__)),
                sha(timing_events.__file__),
                sha(recognition.__file__),
            ]
        ),
        mode="synthetic-Verify",
        formal_eligible=False,
        measured=False,
        measurements=dict.fromkeys(
            (
                *timing_events.WINDOWS,
                "hardware",
                "backend",
                "precision",
                "warmup",
                "synchronization",
                "file_io",
                "transfer",
                "cache",
            )
        ),
        recognition_pin=plan["seal_sha256"],
        identity_pin=plan["identity_pin"],
        plan=plan,
        events=events,
        simulation=simulation,
    )


def simulate_timing(recognition_seal, recognition_pin):
    """仅合成替身。无设备入口，不接收任意时钟、外部耗时或执行回调。"""
    plan = _plan(recognition_seal, recognition_pin)
    events = timing_events.simulate(plan)
    # 固定为可离线写入和还原的 JSON 结构。
    for item in events["batches"]:
        item["batch"]["members"] = list(item["batch"]["members"])
    report = _assemble(plan, events)
    return report, digest(report)


def verify_timing(report, pin, recognition_seal, recognition_pin):
    """只读验封，不执行假时钟。由独立的 F10、F13 摘要回查名册与逐批事件。"""
    need(
        type(report) is dict and type(pin) is str and digest(report) == pin,
        "Missing or damaged synthetic timing receipt",
    )
    plan = _plan(recognition_seal, recognition_pin)
    need(digest(report.get("plan")) == digest(plan), "Timing plan differs from F10")
    try:
        result = _assemble(plan, deepcopy(report.get("events")))
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Malformed timing event") from error
    need(
        digest(result) == pin,
        "Different timing summary, provenance, or measurement status",
    )
    return result
