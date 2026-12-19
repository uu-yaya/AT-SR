"""使用冻结的第 50 轮含球权重对 Volleyball 进行全监督识别，预测时不读取标签。"""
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
from mpgcn.reader.volleyball_reader import VolleyBall_Reader
from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph
from .terminal import add_options, current, terminal
from .access import install_blind_guard
from .observations import observed_coordinates
from .pad.missing_state_parser import get_parameters, parse_observations
from .pipeline import recognition_features, repair_window
from .recognizers.profiles import default_mpgcn, resource, verify

_DEFAULT = default_mpgcn()
WEIGHT_SHA256 = _DEFAULT["weight_sha256"]
CLASSES = tuple(_DEFAULT["classes"])
BATCH = yaml.safe_load(resource(_DEFAULT["model_config"]).read_bytes())["dataset_args"]["eval_batch_size"]


def load_model(weights, device=None, *, profile=None):
    profile = profile or _DEFAULT
    path = Path(weights)
    verify(path, profile["weight_sha256"])
    recorded = json.loads(files("atsr.resources.volleyball").joinpath("provenance.json").read_bytes())
    for relative, expected in recorded["code"].items():
        path_in_package = Path(relative).relative_to("src/mpgcn")
        content = files("mpgcn").joinpath(*path_in_package.parts).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"MP-GCN 构图、特征或网络代码与冻结版本不符 {relative}")
    graph = volleyball_graph()
    training_config = resource(profile["model_config"])
    verify(training_config, profile["model_config_sha256"])
    spec = yaml.safe_load(training_config.read_bytes())
    data = spec["dataset_args"]
    shape = tuple(profile["feature_shape"])
    native = (len(data["inputs"]), 2*data["input_dims"], data["window"][1]-data["window"][0], len(graph.center), 1)
    labels = VolleyBall_Reader(None,None).class2idx
    if (shape != native or list(data["inputs"]) != profile["features"]
            or [labels.get(k) for k in profile["classes"]] != list(range(len(set(labels.values()))))
            or profile["weight_sha256"] != recorded["epoch50_weight_sha256"]):
        raise ValueError("模型配置与已训练的 Volleyball 网络不匹配")
    network = model.create(spec["model_type"], **spec["model_args"], data_shape=shape,
                           num_class=len(profile["classes"]), A=torch.Tensor(graph.A), parts=graph.parts)
    network.atsr_input_shape = shape
    network.atsr_person_ids = tuple(data["person_id"])
    network.atsr_num_classes = len(profile["classes"])
    network.atsr_batch_size = data["eval_batch_size"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != profile["epoch"]:
        raise ValueError("检查点轮次不符")
    network.load_state_dict(checkpoint["model"], strict=True)
    selected = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    return network.to(selected).eval(), selected


def forward(network, device, features):
    values = np.asarray(features, dtype=np.float32)
    batch = getattr(network, "atsr_batch_size", BATCH)
    shape = getattr(network, "atsr_input_shape", tuple(_DEFAULT["feature_shape"]))
    if values.ndim != 6 or values.shape[1:] != shape or not 0 < len(values) <= batch:
        raise ValueError(f"需要 1–{batch} 条形状为 {shape} 的特征")
    padded = np.empty((batch, *values.shape[1:]), dtype=np.float32)
    padded[:len(values)] = values
    padded[len(values):] = values[-1]
    with torch.inference_mode():
        scores = network(torch.from_numpy(padded).to(device))[0][:len(values)].cpu().numpy().copy()
    if scores.shape != (len(values), getattr(network, "atsr_num_classes", len(CLASSES))) or not np.isfinite(scores).all():
        raise ValueError("模型返回了无效的八类分数")
    return scores


def predict_window(human, ball, network, device, *, method="Full", observed=None, occupied=None):
    if method == "Full":
        result = repair_window(human, observed=observed, occupied=occupied)
        features = recognition_features(result, ball)
    elif method == "U":
        _, xy, _, valid, present, _ = parse_observations(human, observed, occupied, get_parameters())
        features = build_features(observed_coordinates(xy, valid & present[None, :, None]), ball)
    else:
        raise ValueError(f"单窗口识别不支持 {method}")
    if trace := current.get():
        trace.features("MSFE", _DEFAULT["features"], features, ball, result.M_remain if method == "Full" else None)
    return forward(network, device, features[None])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human", nargs="?", type=Path)
    parser.add_argument("ball", nargs="?", type=Path)
    parser.add_argument("--experiment", type=Path, help="运行包含数据集、修复及识别器引用的实验 YAML")
    parser.add_argument("--run-name", help="实验输出的新目录")
    parser.add_argument("--recognizer", action="append", help="仅运行实验 YAML 中选定的模型编号，可重复")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--method", choices=("Full", "U"), default="Full")
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--occupied", type=Path)
    parser.add_argument("--output", type=Path, help="保存八类 logits、预测类别和类别顺序")
    parser.add_argument("--verify-handoff", type=Path, help="用公开输入票据封存合成交接探针")
    add_options(parser)
    args = parser.parse_args()
    if args.verify_handoff:
        if not args.run_name or any((args.human, args.ball, args.experiment, args.recognizer,
                args.weights, args.device, args.method != "Full", args.observed, args.occupied, args.output)):
            parser.error("合成交接只接受公开票据和 --run-name")
        from utils.experiment.predict.handoff import run
        try:
            print(run(args.verify_handoff, args.run_name))
        except (KeyError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        return
    with terminal(args) as trace:
        execute(parser, args, trace)


def execute(parser, args, trace):
    if args.experiment:
        if any((args.human, args.ball, args.weights, args.observed, args.occupied, args.output, args.device,
                args.method != "Full")) or args.run_name is None:
            parser.error("实验模式使用 --experiment 和 --run-name，模型和输入由配置指定")
        from utils.experiment.predict.runner import run
        print(run(args.experiment, args.run_name, args.recognizer))
        return
    if args.human is None or args.ball is None or args.run_name or args.recognizer:
        parser.error("请提供人体和球轨迹，或使用 --experiment 和 --run-name")
    install_blind_guard()
    def load(path):
        return np.load(path, allow_pickle=False) if path is not None else None

    weights = args.weights or os.environ.get(_DEFAULT["weight_env"], _DEFAULT["weight"])
    network, device = load_model(weights, args.device)
    human = np.load(args.human, allow_pickle=False)
    ball = np.load(args.ball, allow_pickle=False)
    if trace:
        trace.window(f"单窗口 {args.human.name} · {args.method}")
        trace.event("模型就绪", f"{weights} · {device}")
        trace.event("读取", f"X_in {human.shape}   球 {ball.shape}", args.human, args.ball)
    logits = predict_window(human, ball, network, device, method=args.method,
                            observed=load(args.observed), occupied=load(args.occupied))
    predicted = int(logits.argmax())
    if trace:
        trace.prediction("MP-GCN", CLASSES, logits)
    if args.output:
        with args.output.open("xb") as stream:
            np.savez(stream, logits=logits, prediction=predicted, class_order=CLASSES)
    print(json.dumps(dict(method=args.method, class_id=predicted, activity=CLASSES[predicted],
                          logits=logits.tolist(), class_order=CLASSES), ensure_ascii=False))


if __name__ == "__main__":
    main()
