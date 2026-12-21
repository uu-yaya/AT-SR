"""阶段 B 只使用预设全局阈值与同版训练复核的逐关节阈值。"""

import numpy as np
from utils.io import need


def apply(score, peak, threshold):
    cut = np.asarray(threshold, dtype=np.float64)
    need(
        cut.shape in ((), (score.shape[-1],)) and np.isfinite(cut).all(),
        "Invalid cutoff",
    )
    return peak & (score > cut)


def verified(run, rule, scope, gate):
    """在判定入口的串行读审计内验封，输出仅含本方案参数与来源指纹。"""
    from pathlib import Path
    from . import pad_training as train
    from ..pad_contract import checked_json
    from ..inputs.acceptance import compare
    from utils.io import sha

    need(run and rule in ("G", "J"), "Missing policy calibration")
    path = Path(run).absolute()
    record: dict = {}
    doc, _ = train._unseal(path, record)
    compare("calibration scope", doc["scope"], scope)
    profile = doc["contract"]["profile"]
    param = train.parameters(path, doc, rule)
    values = checked_json(param, doc["parameters"][rule])
    names = profile["joints"]
    alpha = profile["joint_alpha"]
    real = scope == "registered-Verify"
    if real:
        need(
            doc["checks"]["global_match"] and doc["checks"]["G"] == "verified",
            "Frozen global mismatch",
        )
    if rule == "G":
        (value,) = [
            v
            for a, v in zip(values["alpha"], values["thresholds"], strict=True)
            if a == alpha
        ]
        if real:
            compare("frozen threshold", value, gate)
        # 合成标定只验证回执链，G 始终使用冻结参数。
        cutoff = gate
    else:
        cutoff = values["thresholds"]
        need(
            len(cutoff) == len(names) and values["alpha"] == [alpha] * len(names),
            "Incomplete joint calibration",
        )
    need(np.isfinite(cutoff).all(), "Nonfinite policy thresholds")
    return dict(
        calibration_run=str(path),
        calibration=record["seal"],
        training=doc["public_sha256"],
        status=doc["checks"][rule],
        parameter=doc["parameters"][rule],
        unit=profile["unit"],
        alpha=alpha,
        threshold=cutoff,
        joints=names,
        policy_version=sha(__file__),
    )
