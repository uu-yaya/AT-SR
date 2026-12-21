"""Volleyball 单窗 RMFM。始终保留原样 Xrep，转换仅用于构建特征。"""

import numpy as np

from atsr.msfe.residual_missing_feature_masking import mask_residual_features
from atsr.observations import observed_coordinates
from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph
from utils.io import need


def features(xrep, valid, remaining, occupied, ball):
    need(
        valid.shape == remaining.shape == (20, 12, 17)
        and occupied.shape == (12,)
        and xrep.shape == (*valid.shape, 2)
        and valid.dtype == remaining.dtype == occupied.dtype == bool
        and not (valid & remaining).any()
        and np.all((valid | remaining) == occupied[None, :, None]),
        "Invalid final state",
    )
    human = observed_coordinates(xrep, valid).copy()
    converted = ~valid & np.isfinite(xrep).all(-1) & (xrep != 0).any(-1)
    graph = volleyball_graph()
    pre = build_features(human, ball)
    need(pre.dtype == np.float64, "Expected double features")
    post = mask_residual_features(
        pre.copy(), remaining, graph.center, graph.connect_joint
    )
    return dict(
        xrep=xrep,
        valid=valid,
        remaining=remaining,
        occupied=occupied,
        ball=ball,
        human=human,
        converted=converted,
        pre=pre,
        post=post,
    )
