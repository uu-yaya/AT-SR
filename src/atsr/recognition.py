"""Label-free Volleyball full-supervision recognition with the frozen ball-inclusive Epoch 50."""
import argparse
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from mpgcn import model
from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph
from .access import install_blind_guard
from .pipeline import repair_window

WEIGHT_SHA256 = "0f0440aa8373b38d8a69b3f48ad45048cc6b1d70553bb300b85181199e21e74e"
CLASSES = ("r_set", "l_set", "r_spike", "l_spike", "r_pass", "l_pass", "r_winpoint", "l_winpoint")
BATCH = 16


def load_model(weights, device=None):
    path = Path(weights)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("权重 SHA-256 与已登记的含球 Epoch 50 不符")
    recorded = json.loads(files("atsr.resources.volleyball").joinpath("provenance.json").read_bytes())
    for relative, expected in recorded["code"].items():
        path_in_package = Path(relative).relative_to("src/mpgcn")
        content = files("mpgcn").joinpath(*path_in_package.parts).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"MP-GCN 构图、特征或网络代码与冻结版本不符 {relative}")
    graph = volleyball_graph()
    spec = yaml.safe_load(files("atsr.resources.volleyball").joinpath("effective_train_mps.yaml").read_bytes())
    network = model.create(spec["model_type"], **spec["model_args"], data_shape=[4, 4, 20, 216, 1],
                           num_class=8, A=torch.Tensor(graph.A), parts=graph.parts)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != 50:
        raise ValueError("检查点轮次不符")
    network.load_state_dict(checkpoint["model"], strict=True)
    selected = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    return network.to(selected).eval(), selected


def forward(network, device, features):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 6 or values.shape[1:] != (4, 4, 20, 216, 1) or not 0 < len(values) <= BATCH:
        raise ValueError("需要 1–16 条 Volleyball 四路特征")
    padded = np.empty((BATCH, *values.shape[1:]), dtype=np.float32)
    padded[:len(values)] = values
    padded[len(values):] = values[-1]
    with torch.inference_mode():
        scores = network(torch.from_numpy(padded).to(device))[0][:len(values)].cpu().numpy().copy()
    if scores.shape != (len(values), 8) or not np.isfinite(scores).all():
        raise ValueError("模型返回了无效的八类分数")
    return scores


def predict_window(human, ball, network, device, *, method="Full", observed=None, occupied=None):
    if method == "Full":
        result = repair_window(human, observed=observed, occupied=occupied)
        features = build_features(result.coordinates, ball, result.M_remain)
    elif method == "U":
        features = build_features(human, ball)
    else:
        raise ValueError(f"单窗口识别不支持 {method}")
    return forward(network, device, features[None])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human", type=Path)
    parser.add_argument("ball", type=Path)
    parser.add_argument("--weights", type=Path, default=os.environ.get("ATSR_WEIGHTS", "weights/volleyball/epoch50.pth.tar"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--method", choices=("Full", "U"), default="Full")
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--occupied", type=Path)
    parser.add_argument("--output", type=Path, help="保存八类 logits、预测类别和类别顺序")
    args = parser.parse_args()
    install_blind_guard()
    load = lambda path: np.load(path, allow_pickle=False) if path is not None else None
    network, device = load_model(args.weights, args.device)
    logits = predict_window(load(args.human), load(args.ball), network, device, method=args.method,
                            observed=load(args.observed), occupied=load(args.occupied))
    predicted = int(logits.argmax())
    if args.output:
        with args.output.open("xb") as stream:
            np.savez(stream, logits=logits, prediction=predicted, class_order=CLASSES)
    print(json.dumps(dict(method=args.method, class_id=predicted, activity=CLASSES[predicted],
                          logits=logits.tolist(), class_order=CLASSES), ensure_ascii=False))


if __name__ == "__main__":
    main()
