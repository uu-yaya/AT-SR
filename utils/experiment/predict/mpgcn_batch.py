"""V04。只接收已登记的固定批，检查作者网络实际收到的原始输入。"""

import numpy as np
import torch

from utils.io import need
from utils.readers.volleyball_batch import decode, clean_ref
from ..inputs import mpgcn_fixed as fixed
from ..inputs.manifests import content
from ..mpgcn_verify import ROOT, version
from . import mpgcn_direct as direct
from .handoff import only


def name(r):
    return f"{r['split']}/{r['video']}-{r['anchor']}"


def check_window(actual, ref):
    need(set(actual) == set(ref), "Unexpected observation fields")
    for field, v in ref.items():
        a = np.asarray(actual[field])
        need(
            a.shape == np.shape(v) and a.dtype == np.asarray(v).dtype,
            f"{field} type or shape mismatch",
        )
        if not np.array_equal(a, v):
            pos = tuple(map(int, np.argwhere(a != v)[0]))
            raise ValueError(f"{field} differs at {pos}")


def inputs(source, split):
    """V04、后续同批监督或推理共用。返回两个独立构造的数组及无标签索引。"""
    rows = fixed.open_ticket(source, split)
    direct.volleyball_graph()
    actual = []
    expected = []
    evidence = []
    with direct.direct_only():
        for row in rows:
            raw = fixed.get(source.absolute().parent / split, row)
            try:
                with only(ROOT / "uv.lock"):
                    x = decode(row["anchor"], *raw)
                    original = {k: content(np.asarray(v)) for k, v in x.items()}
                    ref = clean_ref(row["anchor"], *raw)
                    check_window(x, ref)
                    expected.append(direct.reference(ref))
                    actual.append(direct.mpgcn_direct.streams(**x))
                    need(
                        original == {k: content(np.asarray(v)) for k, v in x.items()},
                        "Raw input modified",
                    )
                    evidence.append(
                        dict(
                            member=row,
                            raw=original,
                            frames=x["frames"].tolist(),
                            ball_frames=x["ball_frames"][10:30].tolist(),
                            slots=x["persons"].tolist(),
                        )
                    )
            except (TypeError, ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"{name(row)}: {exc}") from exc
    return rows, np.stack(actual), np.stack(expected), evidence


def audit(net, rows, x, expected):
    shape = (16, *direct.mpgcn_direct.SHAPE)
    need(
        x.shape == expected.shape == shape and x.dtype == expected.dtype == np.float32,
        "Wrong batch shape or type",
    )
    captured = []

    def capture(module, args):
        captured.append(args[0].detach().cpu().numpy().copy())

    hook = net.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode(), only(ROOT / "uv.lock"), direct.direct_only():
            logits, _ = net(torch.from_numpy(x))
    finally:
        hook.remove()
    need(
        len(captured) == 1
        and captured[0].shape == shape
        and captured[0].dtype == np.float32,
        "Wrong actual input",
    )
    details = []
    for r, a, b in zip(rows, captured[0], expected, strict=True):
        if (bad := np.argwhere(a != b)).size:
            pos = tuple(map(int, bad[0]))
            raise ValueError(
                f"{name(r)} component {pos}: expected {b[pos]}, got {a[pos]}"
            )
        details.append(dict(key=name(r), actual=content(a), clean_ref=content(b)))
    need(
        logits.shape == (16, 8) and torch.isfinite(logits).all().item(),
        "Invalid dry-run output",
    )
    return dict(shape=list(shape), entries=int(x.size), members=details, different=0)


def verify(source, *, split, out=None):
    cfg, provenance = direct.network_spec()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        net = direct.initialize().eval()
        rows, x, ref, raw = inputs(source, split)
        report = audit(net, rows, x, ref)
    return dict(
        **report,
        raw=raw,
        split=split,
        batch_id=fixed.IDS[split],
        input_version=fixed.document(split, rows)["version"],
        seed=cfg["seed"],
        device="cpu",
        training=False,
        model="fresh MP-GCN",
        forbidden_calls=[],
        upstream=provenance["upstream_git"],
        version=version(
            direct.PROVENANCE,
            "atsr/observations.py",
            "atsr/recognizers/mpgcn_direct.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "utils/experiment/predict/mpgcn_direct.py",
            "utils/experiment/predict/mpgcn_batch.py",
        ),
    )
