"""V03。只用合成窗口，独立复算邻接矩阵和模型前钩子取得的全部标量。"""

from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.csgraph import shortest_path
import torch
from mpgcn import model
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph
from atsr.recognizers import mpgcn_direct
from utils.io import read, sha, need
from utils.readers.volleyball_roster import CLASSES
from ..inputs.manifests import content
from ..mpgcn_verify import ROOT, config, version
from .handoff import only

PARENT = np.array([0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 0, 0, 11, 12, 13, 14, 10])
PROVENANCE = "atsr/resources/volleyball/provenance.json"


@contextmanager
def direct_only():
    """核对当前同步调用栈。由函数定义的模块识别提前绑定的别名。"""
    previous = sys.getprofile()
    need(previous is None or callable(previous), "Cannot chain active profiler")
    blocked = []
    protected = ("atsr.pad.", "atsr.sor.", "atsr.ofmr.", "atsr.msfe.", "atsr.pipeline.")

    def guard(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__") or ""
            if (module + ".").startswith(protected):
                blocked.append(f"Forbidden processing: {module}.{frame.f_code.co_name}")
                raise ValueError(blocked[0])
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(guard)
    try:
        yield
        # 内部捕获了异常，也不能将这次运算登记为直接识别。
        if blocked:
            raise ValueError(blocked[0])
        need(sys.getprofile() is guard, "Direct-input call guard removed")
    finally:
        sys.setprofile(previous)


def network_spec():
    cfg = config()
    src = read(ROOT / PROVENANCE)
    for name, h in src["code"].items():
        path = ROOT / "models" / Path(name).relative_to("src")
        need(sha(path) == h, f"Changed graph or network: {name}")
    return cfg, src


def initialize():
    cfg, _ = network_spec()
    g = volleyball_graph()
    return model.create(
        cfg["model_type"],
        **cfg["model_args"],
        data_shape=mpgcn_direct.SHAPE,
        num_class=len(CLASSES),
        A=torch.tensor(g.A, dtype=torch.float32),
        parts=g.parts,
    )


def graph_check():
    g = volleyball_graph()
    nodes = np.arange(216)
    person = nodes // 18
    np.testing.assert_array_equal(g.center, person * 18)
    np.testing.assert_array_equal(g.connect_joint, person * 18 + PARENT[nodes % 18])
    # 双腕均连接到球。跨人边只连接 (0,1)、(2,3)… 的中心。
    adjacency = np.zeros((216, 216), bool)
    for b in range(0, 216, 18):
        for u, v in [
            (15, 13),
            (13, 11),
            (16, 14),
            (14, 12),
            (11, 5),
            (12, 6),
            (9, 7),
            (7, 5),
            (10, 8),
            (8, 6),
            (5, 0),
            (6, 0),
            (1, 0),
            (3, 1),
            (2, 0),
            (4, 2),
            (9, 17),
            (10, 17),
        ]:
            adjacency[b + u, b + v] = True
        if b % 36 == 0:
            adjacency[b, b + 18] = True
    dist = shortest_path(adjacency | adjacency.T, directed=False, unweighted=True)
    degree = (dist <= 10).sum(axis=0)
    cross = person[:, None] != person
    layers = [(dist == 0) / degree]
    for n in range(1, 11):
        for mask in (~cross, cross):
            layers.append(((dist == n) & mask) / degree)
    np.testing.assert_allclose(g.A, np.stack(layers), rtol=0, atol=1e-16)
    return dict(
        center=list(map(int, g.center)),
        parent=list(map(int, g.connect_joint)),
        adjacency=content(g.A),
    )


def fixture():
    frames = np.arange(90, 110)
    t, p, j = np.indices((20, 12, 17))
    xy = np.stack([90 + t + 100 * p + 2 * j, 200 + 2 * t + 5 * p + j], -1).astype(float)
    xy[10, 7, 10, 0] += 1900
    xy[:, 3] = 0
    xy[9, 0, 1] = 0
    obs = (xy != 0).any(-1)
    obs[5, 2, 9] = False
    bf = np.arange(80, 121)
    ball = np.stack([bf, bf * 3], axis=-1)
    ball[22] = 0
    return dict(
        anchor=100,
        frames=frames,
        xy=xy,
        observed=obs,
        occupied=obs.any((0, 2)),
        persons=np.arange(12),
        joints=np.arange(17),
        ball_frames=bf,
        ball=ball,
    )


def reference(d):
    """直接按每个节点与实际帧号求四路分量，不调用模型的图与特征函数。"""
    x = np.zeros((20, 216, 2))
    for slot in range(12):
        base = 18 * slot
        x[:, base : base + 17] = np.where(
            d["observed"][:, slot, :, None], d["xy"][:, slot], 0
        )
        timeline = dict(zip(d["ball_frames"], d["ball"], strict=True))
        x[:, base + 17] = [timeline[f] for f in d["frames"]]
    y = np.zeros((4, 20, 216, 4))
    for node in range(216):
        base = node // 18 * 18
        joint = x[:, node]
        bone = joint - x[:, base + PARENT[node % 18]]
        y[0, :, node, :2] = joint
        y[0, :, node, 2:] = joint - x[:, base]
        y[2, :, node, :2] = bone
        y[2, :, node, 2:] = np.arccos(
            bone / (np.linalg.norm(bone, axis=-1, keepdims=True) + 0.0001)
        )
        for i, values in [(1, joint), (3, bone)]:
            y[i, :18, node, :2] = values[1:19] - values[:18]
            y[i, :18, node, 2:] = values[2:] - values[:18]
    return y.transpose(0, 3, 1, 2)[..., None].astype(np.float32)


def check(d, actual):
    expected = reference(d)
    need(
        actual.shape == expected.shape and actual.dtype == np.float32,
        "MP-GCN shape or dtype",
    )
    if (bad := np.argwhere(actual != expected)).size:
        pos = tuple(map(int, bad[0]))
        raise ValueError(
            f"component {pos}: expected {expected[pos]}, got {actual[pos]}"
        )
    return content(expected)


def verify(*, out=None):
    cfg, src = network_spec()
    graph = graph_check()
    x = fixture()
    raw = {k: np.copy(v) for k, v in x.items()}
    captured = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        net = initialize().eval()

        def before(_module, inputs):
            captured.append(inputs[0].detach().cpu().numpy().copy())

        hook = net.register_forward_pre_hook(before)
        try:
            with torch.inference_mode(), only(ROOT / "uv.lock"), direct_only():
                a = mpgcn_direct.streams(**x)
                logits, _ = net(torch.from_numpy(a[None]))
        finally:
            hook.remove()
    need(
        len(captured) == 1 and captured[0].shape == (1, *mpgcn_direct.SHAPE),
        "Incorrect model batch",
    )
    need(
        logits.shape == (1, len(CLASSES)) and torch.isfinite(logits).all().item(),
        "Nonfinite synthetic scores",
    )
    for k, v in raw.items():
        np.testing.assert_array_equal(v, x[k])
    y = captured[0][0]
    expected = check(x, y)
    return dict(
        version=version(
            PROVENANCE,
            "atsr/observations.py",
            "atsr/recognizers/mpgcn_direct.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "utils/experiment/predict/mpgcn_direct.py",
        ),
        upstream=src["upstream_git"],
        seed=cfg["seed"],
        device="cpu",
        shape=list(captured[0].shape),
        frames=x["frames"].tolist(),
        ball=x["ball"][10:30].tolist(),
        graph=graph,
        inputs={k: content(v) for k, v in raw.items()},
        expected=expected,
        actual=content(y),
        entries=int(y.size),
        different=0,
        forbidden_calls=[],
        masked_placeholder=[float(x["xy"][5, 2, 9, 0]), float(y[0, 0, 5, 45, 0])],
        wrist=[float(x["xy"][10, 7, 10, 0]), float(y[0, 0, 10, 136, 0])],
        outputs=content(logits.numpy()),
        training=False,
    )
