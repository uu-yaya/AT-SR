"""F07。只使用冻结的 216 节点图与 NumPy，不导入识别器或训练框架。"""

import numpy as np

from atsr.msfe.residual_missing_feature_masking import mask_residual_features
from atsr.observations import observed_coordinates
from utils.io import need
from utils.readers.volleyball_features import dependency_mask
from .pad_contract import ROOT, checked_json

GRAPH = "6b0a0033bb4b6ed09c92bcbe8a04bc301fb6049068440007a198641f26abf1f5"
SHAPE = (4, 4, 20, 216, 1)
LABELS = ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")


def layout():
    """以仓库钉住的拓扑文件为准，不依赖本地未入库的上游安装。"""
    return checked_json(ROOT / "atsr/resources/volleyball/graph.json", GRAPH)


def reference(xy, valid, ball):
    """按 P4 的 12 个槽位各自附上同帧球，按 J、V、B、M 构建双精度四路。"""
    need(
        xy.shape == (20, 12, 17, 2)
        and valid.shape == xy.shape[:-1]
        and valid.dtype == bool
        and ball.shape == (20, 2)
        and np.isfinite(ball).all(),
        "Invalid feature window",
    )
    graph = layout()
    nodes = np.empty((20, 12, 18, 2), dtype=np.float64)
    nodes[:, :, :17] = observed_coordinates(xy, valid)
    nodes[:, :, 17] = ball[:, None]
    pos = nodes.reshape(20, 216, 2).transpose(2, 0, 1)
    out = np.zeros(SHAPE, np.float64)
    j, v, b, m = out[..., 0]
    j[:2] = pos
    j[2:] = pos - pos[:, :, graph["center"]]
    b[:2] = pos - pos[:, :, graph["connect_joint"]]
    b[2:] = np.arccos(b[:2] / (np.sqrt(b[0] ** 2 + b[1] ** 2) + 1e-4))
    for base, motion in ((pos, v), (b[:2], m)):
        for step, start in ((1, 0), (2, 2)):
            motion[start : start + 2, :18] = base[:, step : 18 + step] - base[:, :18]
    need(np.isfinite(out).all(), "Invalid constructed features")
    return out


def build_features(xy, valid, remaining, occupied, ball):
    """输入原样坐标、有效和剩余掩码、槽位及 20 帧球，返回同源的屏蔽前后 float64。"""
    need(
        valid.shape == remaining.shape == (20, 12, 17)
        and occupied.shape == (12,)
        and valid.dtype == occupied.dtype == remaining.dtype == bool
        and not (valid & remaining).any()
        and np.all((valid | remaining) == occupied[None, :, None]),
        "Invalid residual state",
    )
    graph = layout()
    pre = reference(xy, valid, ball)
    post = mask_residual_features(
        pre.copy(), remaining, graph["center"], graph["connect_joint"]
    )
    return pre, post


def defined(occupied):
    """剔除整窗空槽及运动分支末两帧的结构零。"""
    mask = np.broadcast_to(occupied.repeat(18), SHAPE[:-1]).copy()
    mask[[1, 3], :, 18:] = False
    return mask


def dependencies(missing, occupied, invalid_ball=None):
    """以标量为单位取实际读取的所有缺点和缺球的并集。"""
    nodes = np.zeros((20, 12, 18), bool)
    nodes[:, :, :17] = missing
    if invalid_ball is not None:
        nodes[:, :, 17] = invalid_ball[:, None]
    return dependency_mask(nodes.reshape(20, 216), layout())[..., 0] & defined(occupied)


def check_input(result, method):
    """从封存的坐标和独立依赖掩码核对入网值，禁用预测或屏蔽入口。"""
    r = result[method]
    occupied = result["occupied"]
    dep = dependencies(r["M_remain"], occupied)
    need(
        method in ("A", "B")
        and all(
            result[k].shape == SHAPE and result[k].dtype == np.float64
            for k in ("pre", "post")
        ),
        "Wrong construction precision",
    )
    graph = layout()
    human = np.where(r["post_valid"][..., None], r["coordinates"], 0.0)
    ball = np.broadcast_to(result["ball"][10:30, None, None, :], (20, 12, 1, 2))
    # 直接按图索引和时间关系核对封存的每组通道，不调用预测构建或屏蔽入口。
    pos = np.concatenate((human, ball), axis=2).reshape(20, 216, 2).transpose(2, 0, 1)
    bone = pos - pos[:, :, graph["connect_joint"]]
    key = "AT-SR" if method == "B" else "w/o OFMR"

    def check(stream, start, x):
        loc = stream, slice(start, start + 2)
        masked = np.where(dep[loc], np.pi / 2 if (stream, start) == (2, 2) else 0.0, x)
        need(
            np.array_equal(
                masked.astype(np.float32), result["features"][key][loc][..., 0]
            ),
            "Wrong " + key + " features",
        )
        if method == "B":
            need(
                np.array_equal(x, result["pre"][loc][..., 0])
                and np.array_equal(masked, result["post"][loc][..., 0]),
                "Wrong JVBM or residual mask",
            )

    check(0, 0, pos)
    check(0, 2, pos - pos[:, :, graph["center"]])
    check(2, 0, bone)
    check(2, 2, np.arccos(bone / (np.sqrt((bone**2).sum(0)) + 1e-4)))
    for stream, base in ((1, pos), (3, bone)):
        for step in (1, 2):
            diff = np.zeros_like(base)
            diff[:, :18] = base[:, step : step + 18] - base[:, :18]
            check(stream, 2 * (step - 1), diff)
    return dep
