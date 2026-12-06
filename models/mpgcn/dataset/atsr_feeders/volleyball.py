"""Full-supervision Volleyball: COCO-17 repair, original ball, official graph and streams."""
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json

import numpy as np
import yaml

from atsr.msfe.residual_missing_feature_masking import mask_residual_features
from atsr.pipeline import repair_window
from ..graphs import Graph
from ..utils import graph_processing, multi_input
from ..volleyball_feeder import Volleyball_Feeder

RESOURCE = "atsr.resources.volleyball"


@lru_cache(maxsize=1)
def volleyball_graph():
    resources = files(RESOURCE)
    spec = resources.joinpath("effective_train_mps.yaml").read_bytes()
    if sha256(spec).hexdigest() != "4633277dfc5ffb25160268acb05ee3ec1fd00ee7f9efea52deba6d2c157fd1e3":
        raise ValueError("Epoch 50 配置指纹不同")
    config = yaml.safe_load(spec)
    graph = Graph(config["dataset"], **config["dataset_args"])
    topology = {k: list(map(int, getattr(graph, k))) for k in ("center", "connect_joint")}
    canonical = (json.dumps(topology, separators=(",", ":")) + "\n").encode()
    if (canonical != resources.joinpath("graph.json").read_bytes()
            or sha256(canonical).hexdigest() != "6b0a0033bb4b6ed09c92bcbe8a04bc301fb6049068440007a198641f26abf1f5"):
        raise ValueError("官方构图与冻结的 216 节点中心或父节点不一致")
    return graph


def build_features(human, ball, remaining=None):
    human, ball = np.asarray(human, dtype=np.float64), np.asarray(ball, dtype=np.float64)
    if human.shape != (20, 12, 17, 2) or ball.shape != (20, 2):
        raise ValueError("Volleyball 识别需要 (20,12,17,2) 人体坐标和 (20,2) 原始球轨迹")
    if not np.isfinite(human).all() or not np.isfinite(ball).all():
        raise ValueError("人体坐标或球轨迹存在非有限值")
    nodes = np.empty((20, 12, 18, 2), dtype=np.float64)
    nodes[:, :, :17] = human
    nodes[:, :, 17] = ball[:, None]
    graph = volleyball_graph()
    panoramic = graph_processing(nodes.transpose(3, 0, 2, 1), graph.graph, "default")
    streams = multi_input(panoramic, graph.connect_joint, "JVBM", graph.center)
    if remaining is not None:
        mask_residual_features(streams, remaining, graph.center, graph.connect_joint)
    return streams


class ATSRVolleyballFeeder(Volleyball_Feeder):
    """Labelled baseline-compatible entry for the official training/evaluation driver."""
    def __init__(self, **kwargs):
        graph = kwargs["graph"]
        if (graph.graph != "coco_ball-12" or not kwargs.get("ball") or
                kwargs.get("window") != [10, 30] or kwargs.get("inputs") != "JVBM" or
                kwargs.get("processing", "default") != "default" or
                kwargs.get("input_dims", 2) != 2 or list(kwargs.get("person_id", [])) != list(range(12))):
            raise ValueError("AT-SR 1.0.0 识别配置适用于 Volleyball 全监督含球 20 帧窗口")
        reference = volleyball_graph()
        if not (np.array_equal(graph.center, reference.center) and
                np.array_equal(graph.connect_joint, reference.connect_joint) and
                np.array_equal(graph.A, reference.A)):
            raise ValueError("模型图与冻结 Volleyball 图不符")
        super().__init__(**kwargs)

    def __getitem__(self, idx):
        nodes = self.data[idx].transpose(1, 3, 2, 0)
        result = repair_window(nodes[:, :, :17])
        features = build_features(result.model_coordinates, nodes[:, 0, 17], result.M_remain)
        label, name = self.label[idx]
        return features, label, name
