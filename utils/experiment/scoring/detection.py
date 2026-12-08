"""用 PAD 掩码和人工扰动真值复算论文表 2-3 的检测指标。"""
from typing import TypedDict

import numpy as np


class DetectionRate(TypedDict):
    numerator: int
    denominator: int
    value: float | None


def _rate(numerator: int, denominator: int) -> DetectionRate:
    return DetectionRate(numerator=numerator, denominator=denominator,
                         value=numerator / denominator if denominator else None)


def _mask(name: str, array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.asarray(array)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError(f"{name} 应为形状 {shape} 的布尔掩码，实际为 {mask.shape}、{mask.dtype}")
    return mask


def detection_metrics(*, frames: np.ndarray, detection_domain: np.ndarray, can: np.ndarray,
                      alarm: np.ndarray, reference_observed: np.ndarray, offset: np.ndarray,
                      missing: np.ndarray) -> dict[str, DetectionRate]:
    """从一个方法、一个扰动版本的数组计算检测指标。

    单片段轴序为（窗口帧，球员槽，关节），批量输入在最前面加片段轴。
    frames 是各片段共用的窗口内帧号 2…17。can、alarm 仅含这 16 帧；
    detection_domain 可传 PAD 全窗输出或对应的 16 个中心行。
    reference_observed、offset、missing 来自独立评分真值，均覆盖全窗。
    offset 只允许落在中心帧。检测域内每个点须有扰动前原始观测。

    返回 cov、rec、prec、uar 各自的 numerator、denominator 和 value
    （0–1，空分母为 None）。分批评分时分别相加整数分子和分母再求比率。
    """
    frames = np.asarray(frames)
    centres = slice(2, 18)
    if frames.dtype.kind not in "iu" or not np.array_equal(frames, np.arange(2, 18)):
        raise ValueError("frames 应为窗口内按顺序排列的整数帧号 2 至 17")

    reference = np.asarray(reference_observed)
    if reference.ndim not in (3, 4) or reference.shape[-3] != 20 or reference.dtype != np.bool_:
        raise ValueError("reference_observed 应为形状 (..., 20, 球员槽, 关节) 的单片段或批量布尔掩码")
    centre_reference = reference[..., centres, :, :]
    offset = _mask("offset", offset, reference.shape)
    missing = _mask("missing", missing, reference.shape)
    can = _mask("can", can, centre_reference.shape)
    alarm = _mask("alarm", alarm, centre_reference.shape)
    edge_frames = (0, 1, 18, 19)
    invalid_frames = [f"第 {t} 帧" for t in edge_frames if offset[..., t, :, :].any()]
    if invalid_frames:
        raise ValueError(f"人工偏移 offset 超出中心范围 2 至 17：{'、'.join(invalid_frames)}")

    domain = np.asarray(detection_domain)
    full_window = domain.shape == reference.shape
    domain_reference = reference if full_window else centre_reference
    domain = _mask("detection_domain", domain, domain_reference.shape)
    unobserved = domain & ~domain_reference
    if unobserved.any():
        index = np.unravel_index(unobserved.argmax(), unobserved.shape)
        row, player, joint = index[-3:]
        frame = row if full_window else frames[row]
        clip = f"片段 {index[0]}，" if domain.ndim == 4 else ""
        raise ValueError(f"detection_domain 包含扰动前无有效观测的位置："
                         f"{clip}第 {frame} 帧，球员槽 {player}，关节 {joint}")
    if full_window:
        if domain[..., :2, :, :].any() or domain[..., 18:, :, :].any():
            raise ValueError("detection_domain 在中心帧以外应为空")
        domain = domain[..., centres, :, :]

    if np.any(offset & missing):
        raise ValueError("人工扰动 offset 与 missing 掩码不能重叠")
    if np.any((offset | missing) & ~reference):
        raise ValueError("人工扰动必须位于 reference_observed 有效点上")
    centre_missing = missing[..., centres, :, :]
    if np.any(domain & centre_missing):
        raise ValueError("detection_domain 不能包含已人工抹去的 missing 位置")
    if np.any(can & ~domain):
        raise ValueError("can 必须是 detection_domain 的子集")
    if np.any(alarm & ~can):
        raise ValueError("alarm 必须是 can 的子集")

    centre_offset = offset[..., centres, :, :]
    background = centre_reference & ~centre_missing & ~centre_offset
    hits = int(np.count_nonzero(alarm & centre_offset))
    return {
        "cov": _rate(int(np.count_nonzero(can)), int(np.count_nonzero(domain))),
        "rec": _rate(hits, int(np.count_nonzero(offset))),
        "prec": _rate(hits, int(np.count_nonzero(alarm))),
        "uar": _rate(int(np.count_nonzero(alarm & background)), int(np.count_nonzero(background))),
    }
