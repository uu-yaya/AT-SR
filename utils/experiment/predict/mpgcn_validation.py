"""V08。合成验证封存和作者网络的独立末批实算，预测域仅开放一份无标签输入。"""

import json
import numpy as np
import torch
from utils.io import need, save, sha
from utils.readers.volleyball_roster import CLASSES
from ..inputs.build import fingerprint
from ..inputs.manifests import content
from ..mpgcn_validation import metadata, weights
from ..mpgcn_verify import ROOT, version
from .handoff import only


def records(keys, scores):
    need(
        scores.dtype == torch.float32
        and scores.shape == (len(keys), len(CLASSES))
        and torch.isfinite(scores).all().item(),
        "Invalid batch logits",
    )
    return [
        dict(member=k, scores=s, prediction=p)
        for k, s, p in zip(
            keys, scores.tolist(), scores.argmax(dim=1).tolist(), strict=True
        )
    ]


def compare_tail(direct, cropped, tolerance):
    need(len(direct) == len(cropped) == 5, "Expected five final members")
    need(len({r["member"] for r in direct}) == 5, "Duplicate tail member")
    errors = []
    for d, c in zip(direct, cropped, strict=True):
        k = d["member"]
        need(
            k == c["member"] and d["prediction"] == c["prediction"],
            f"{k}: tail identity or prediction mismatch",
        )
        x, y = np.asarray(d["scores"]), np.asarray(c["scores"])
        for z in (x, y):
            need(
                z.shape == (len(CLASSES),)
                and np.isfinite(z).all()
                and int(z.argmax()) == d["prediction"],
                f"{k}: invalid tail row",
            )
        delta = float(np.max(np.abs(x - y)))
        limit = tolerance * max(1.0, float(np.max(np.abs(x))))
        need(delta <= limit, f"{k}: tail max error {delta} exceeds {limit}")
        errors.append(delta)
    return max(errors)


def batch(forward, keys, values, size):
    need(0 < len(keys) == len(values) <= size, "Invalid batch")
    direct = records(keys, forward(values))
    if len(keys) == size:
        return direct, None
    # 与原有含球识别相同，复制末项补齐，先检查实际输出，再只保留前五项。
    indices = list(range(len(keys))) + [len(keys) - 1] * (size - len(keys))
    padded = records([keys[i] for i in indices], forward(values[indices]))
    return direct, padded[: len(keys)]


def predict(source, *, out, model, epoch):
    meta = metadata(model, epoch)
    path = source.absolute()
    need(
        path.parent.name == "public"
        and path.name == meta["public_id"] + ".json"
        and path.resolve() == path,
        "Expected V08 public ticket",
    )
    weight = torch.from_numpy(weights(model))
    rows: list[dict] = []
    with torch.inference_mode(), only(path):
        doc = json.loads(path.read_bytes())
        need(fingerprint(doc) == meta["public_id"], "Invalid synthetic public ticket")
        x = torch.tensor(doc["inputs"], dtype=torch.float32)
        for size in meta["sizes"]:
            start = len(rows)
            interval = slice(start, start + size)
            direct, cropped = batch(
                lambda v: torch.nn.functional.linear(v, weight),
                doc["members"][interval],
                x[interval],
                meta["sizes"][0],
            )
            rows.extend(direct)
        need(
            cropped is not None and len(rows) == len(doc["members"]),
            "Incomplete validation",
        )
        compare_tail(direct, cropped, 0.0)
        need(
            fingerprint({"weight": content(weight.numpy())}) == meta["model_sha256"],
            "Changed probe weights",
        )
        result = dict(meta=meta, rows=rows, padded_tail=cropped)
    seal = out / "round.json"
    save(seal, result)
    return dict(seal=str(seal), seal_sha256=sha(seal), metadata=meta, members=len(rows))


def state(net):
    return fingerprint(
        {
            name: content(x.detach().cpu().numpy())
            for name, x in net.state_dict().items()
        }
    )


def author_tail(*, out=None):
    """额外的作者网络干跑。五个合成窗只做批维度数值比较，不参与 A/B 账本。"""
    from . import mpgcn_direct as direct

    cfg, src = direct.network_spec()
    size = cfg["dataset_args"]["eval_batch_size"]
    tolerance = 1e-5
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        net = direct.initialize().eval()
        before = state(net)
        with torch.inference_mode(), only(ROOT / "uv.lock"), direct.direct_only():
            samples = []
            for i in range(5):
                x = direct.fixture()
                x["xy"][10, 7, 10, 0] += 137 * i
                samples.append(direct.mpgcn_direct.streams(**x))
            data = np.stack(samples)
            keys = [fingerprint(content(v)) for v in samples]
            need(len(set(keys)) == 5, "Duplicate tail window")
            a, b = batch(lambda v: net(v)[0], keys, torch.from_numpy(data), size)
            error = compare_tail(a, b, tolerance)
            after = state(net)
            need(
                before == after and not net.training,
                "Model parameters or buffers changed",
            )
    return dict(
        version=version(
            direct.PROVENANCE,
            "atsr/observations.py",
            "atsr/recognizers/mpgcn_direct.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "utils/experiment/predict/mpgcn_direct.py",
            "utils/experiment/predict/mpgcn_validation.py",
            "utils/experiment/predict/handoff.py",
        ),
        upstream=src["upstream_git"],
        seed=cfg["seed"],
        device="cpu",
        dtype="float32",
        training=False,
        model_before=before,
        model_after=after,
        direct=a,
        cropped=b,
        padded_size=size,
        max_abs=error,
        tolerance=tolerance,
        rule="per window max_abs <= tolerance * max(1, max_abs(direct)); exact key and argmax",
    )
