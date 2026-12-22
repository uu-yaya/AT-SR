"""F14 隔离进程内的故障与停止探针。无外部入口或任务派发。"""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from unittest.mock import patch

from utils.io import need
from . import ofmr_cli, train_preflight
from . import preflight_pad as pad, preflight_presentation as presentation
from . import preflight_recognition as recognition, preflight_selection as selection
from . import preflight_sources as sources, preflight_timing as timing
from .preflight import digest


def _deny(*args, **kwargs):
    raise AssertionError("Unexpected access before rejection")


def stops():
    """仅在单线程隔离自验中调用。向四个入口送内存参数，禁止读写、建模与旧分派。"""
    blocked = {}
    entries = (ofmr_cli.inputs, ofmr_cli.predict, ofmr_cli.score, train_preflight.main)
    for role, flag in (("training", "--train"), ("formal", "--formal")):
        for entry in entries:
            message = StringIO()
            with (
                patch.object(sys, "argv", ["probe", flag]),
                patch.object(Path, "open", _deny),
                patch.object(Path, "mkdir", _deny),
                patch("builtins.open", _deny),
                patch.dict(
                    sys.modules, {"torch": None, "mpgcn": None, "filelock": None}
                ),
                patch.multiple(
                    ofmr_cli.sor_cli, inputs=_deny, predict=_deny, score=_deny
                ),
                redirect_stderr(message),
            ):
                try:
                    entry()
                except SystemExit as error:
                    need(
                        error.code == 2 and "are disabled" in message.getvalue(),
                        "Wrong stop reason",
                    )
                else:
                    raise ValueError(f"Execution stop missing for {entry.__name__}")
        blocked[role] = True
    return blocked


def _rejected(probe, reason):
    try:
        probe()
    except ValueError as error:
        need(reason in str(error), f"Unexpected rejection: {error}")
        return str(error)
    raise ValueError("Fault accepted")


def _case(stage, reason, unaffected, evidence):
    return dict(
        stage=stage,
        blocked=True,
        reason=reason,
        unaffected=unaffected,
        restored=True,
        restored_pin=evidence,
    )


def exercise(a, pins):
    out = {}
    r, k = a["recognition"], pins["recognition"]

    def clocks(seal):
        timing.verify_timing(a["timing"], pins["timing"], seal, k)

    # 另算一个自洽的旧登记摘要，仍须对照当前预登记。计时不依赖图表规则。
    def preview(rules, pin):
        return presentation.preview_change(
            a["presentation"],
            pins["presentation"],
            rules,
            pin,
            "color",
            item="recognition-main",
        )

    wrong = dict(a["rules"], version=digest("earlier"))
    reason = _rejected(
        lambda: preview(wrong, digest(wrong)), "Unregistered presentation"
    )
    clocks(r)
    result = preview(a["rules"], pins["rules"])
    need(
        result["reuse_value_pin"]
        == a["presentation"]["items"]["recognition-main"]["value_pin"],
        "F12 recovery changed values",
    )
    out["wrong_version"] = _case("F12", reason, ["F13"], pins["rules"])

    # 同数替换一位验证成员。即便重签坏件也应在读标签前拦截。
    row = a["series"]["epochs"][0]
    rows = list(row["seal"]["predictions"])
    rows[0] = dict(rows[0], member=rows[1]["member"])
    changed = dict(row["seal"], predictions=rows)
    reason = _rejected(
        lambda: sources.score(changed, digest(changed), _deny), "wrong member"
    )
    pad.fit.verify_calibration(a["calibration"], pins["calibration"])
    approved = sources.score(row["seal"], row["seal_sha256"], sources.synthetic_private)
    need(
        approved["seal_sha256"] == a["selection"]["ledger"][0]["seal_sha256"],
        "F09 recovery changed validation prediction",
    )
    out["wrong_member"] = _case("F09", reason, ["F04"], row["seal_sha256"])

    # C13 缺一件。保留独立首次摘要，检查受影响的 4.4 和无关的 48 份区间、计时。
    key = "AT-SR:C13:1"
    pieces = dict(r["pieces"])
    del pieces[key]
    partial = dict(r, pieces=pieces)
    reason = _rejected(
        lambda: recognition.verify_recognition(partial, k, scope="4.4"), key
    )
    projected = recognition.verify_recognition(partial, k, scope="intervals")
    need(len(projected["pieces"]) == 48, "Changed interval scope")
    del projected
    clocks(partial)
    restored = recognition.verify_recognition(r, k, scope="4.4")
    need(pad._pin(restored["pieces"][key]) == r["pins"][key], "Wrong C13 recovery")
    del restored
    out["partial"] = _case("F10", reason, ["intervals", "F13"], r["pins"][key])

    # 保留 F03 清单及预测不变，只破坏一个评分参照坐标。
    def validate(private):
        return pad.score_pad(
            a["validation_pad"], pins["validation_pad"], lambda: private
        )

    private = a["validation_private"]
    truth = list(private["evaluation"])
    xy = truth[0]["reference"].copy()
    xy.flat[0] += 1
    truth[0] = dict(truth[0], reference=xy)
    reason = _rejected(
        lambda: validate(dict(private, evaluation=truth)), "Wrong F03 token"
    )
    clocks(r)
    verified = validate(private)
    need(
        verified["pin"] == pins["validation_pad"]
        and verified["actual_records"] == 10 * a["meta"]["sample_size"],
        "F03 scoring scope changed during recovery",
    )
    out["damaged_source"] = _case("F03", reason, ["F13"], pins["validation_private"])

    # F09 交接不能升级为正式凭据。恢复仅复核原有合成用途，两个停止条件仍成立。
    def identity(purpose):
        return selection.verify_identity(
            a["identity"], pins["identity"], run_id=a["meta"]["run_id"], purpose=purpose
        )

    reason = _rejected(lambda: identity("Formal"), "No Formal")
    blocked = stops()
    need(
        all(blocked.values())
        and digest(identity("synthetic-Verify")) == r["identity_pin"],
        "F09 changed identity or authorization",
    )
    out["unauthorized"] = _case("F09", reason, ["synthetic-Verify"], pins["identity"])
    return out
