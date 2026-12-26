"""仅用一个训练片段核对官方弱监督读取器、双通道输入及两种窗口的四路特征。"""

from importlib.resources import files
from pathlib import Path
import pickle
from .roster import checked
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from mpgcn.dataset import Graph, Volleyball_Feeder
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from mpgcn.dataset.utils import multi_input
from mpgcn.reader import VolleyBall_Weak_Reader
from utils.io import bits, need, read, sha
from utils.readers.volleyball_inventory import SAMPLE, TEST, VALIDATION
from .native import read_clip, window

CONFIG = Path(__file__).resolve().parents[3] / "config/volleyball-weak/mpgcn.yaml"


def _single_clip(root, video, clip, tmp, hashes):
    out = tmp / "generated"
    reader = VolleyBall_Weak_Reader(tmp, out)
    need(int(video) in reader.training_samples, "Not an upstream training video")
    reader.training_samples = [int(video)]
    # 上游读取器需要一个类别键。只在隔离目录提供占位值，绝不访问真实标注。
    labels = tmp / "videos" / video / "annotations.txt"
    labels.parent.mkdir(parents=True)
    labels.write_text(f"{clip}.jpg r_set\n", encoding="utf-8")
    joints = Path("joints") / video / clip
    ball = Path("volleyball_ball_annotation") / video / f"{clip}.txt"
    (tmp / joints).mkdir(parents=True)
    (tmp / ball).parent.mkdir(parents=True)
    for rel in [ball, *(joints / f"{i:06d}" for i in range(41))]:
        content = (
            (root / rel).read_bytes()
            if hashes is None
            else checked(root, str(rel), hashes)
        )
        (tmp / rel).write_bytes(content)
    reader.gendata("train")
    return out


def _equal(actual, reference, field):
    need(np.array_equal(actual, reference), f"Upstream mismatch: {field}")


def probe(root: Path, video: str, clip: str, *, hashes=None) -> dict:
    """不读取原始活动标签，不创建评估集，不加载模型。任一核验不符即失败。"""
    name = f"{video}-{clip}"
    need(
        isinstance(video, str)
        and isinstance(clip, str)
        and SAMPLE.fullmatch(name)
        and int(video) in set(range(55)) - TEST - VALIDATION
        and int(clip) in read(files("utils.readers") / "volleyball_clips.json")[video],
        "Expected a registered training clip",
    )
    cfg = yaml.safe_load(CONFIG.read_bytes())
    args = cfg["dataset_args"].copy()
    need(
        cfg["dataset"] == "volleyball"
        and args["graph"] == "coco_ball-12"
        and args["inputs"] == "JVBM"
        and args["ball"] is True
        and args["person_id"] == list(range(12)),
        "Unexpected weak Volleyball configuration",
    )
    graph = Graph(cfg["dataset"], **args)
    del args["graph"]
    with TemporaryDirectory(prefix="atsr-weak-probe-") as folder:
        out = _single_clip(root, video, clip, Path(folder), hashes)
        raw = read_clip(Path(folder), video, clip)
        common = window(raw)
        _equal(raw.pose, np.load(out / "train_data.npy")[0], "pose")
        _equal(raw.ball, np.load(out / "train_object_data.npy")[0, :, 0, :2], "ball")
        # 只反序列化本次临时目录中由 gendata 刚生成的跟踪记录。
        with (out / "train_trackings.pkl").open("rb") as stream:
            _equal(raw.ids, pickle.load(stream)[video][clip], "track IDs")

        args.update(root_folder=out, object_folder=out, debug=cfg["debug"])
        receipt = {}
        for key, sample, frames, span in (
            ("WS-41", raw, 41, [0, 41]),
            ("WS-20", common, 20, [10, 30]),
        ):
            if frames == 20:
                args["window"] = span
                _equal(sample.ids, raw.ids[10:30], "common IDs")
            feeder = Volleyball_Feeder(phase="train", graph=graph, **args)
            need(
                len(feeder) == 1 and feeder.window == span and feeder.input_dims == 2,
                f"Unexpected upstream {key} window or channels",
            )
            streams, _, sample_id = feeder[0]
            need(
                sample_id == name
                and streams.shape == (4, 4, frames, 216, 1)
                and np.isfinite(streams).all(),
                f"Invalid upstream {key} features",
            )
            xy = sample.pose[..., :2]
            ball = np.broadcast_to(sample.ball[:, None, None, :], (frames, 12, 1, 2))
            nodes = np.concatenate((xy, ball), axis=2)
            _equal(feeder.data[0], nodes.transpose(3, 0, 2, 1), f"{key} xy")
            # 两种窗口都从坐标重建运动，不能切片已有的 41 帧运动特征。
            if frames == 41:
                data = nodes.reshape(frames, 216, 2).transpose(2, 0, 1)[..., None]
                expected = multi_input(data, graph.connect_joint, "JVBM", graph.center)
            else:
                expected = build_features(xy, sample.ball)
            _equal(streams, expected, f"{key} JVBM")
            receipt[key] = dict(
                window=span,
                shape=list(streams.shape),
                xy_equal=True,
                jvbm_equal=True,
                features_sha256=bits(streams),
            )
    return dict(
        sample=name,
        split="train",
        config_sha256=sha(CONFIG),
        input_dims=2,
        pose_equal=True,
        ids_equal=True,
        ball_equal=True,
        windows=receipt,
        activity_labels=False,
        official_test=False,
        inference=False,
        verified=True,
    )
