"""NBA 工程核验、独立训练、预测封存与九类评分。每条命令只执行一个阶段。"""

import argparse
from functools import partial
from pathlib import Path

from utils.io import need, read, save, sha
from . import matrix, readiness, recognition, training


def _binding(training_dir, predictions, proof):
    """同时约束已核验实现、训练回执、实际最佳权重和本轮预测。"""
    trained = training_dir / "trained.json"
    seal = predictions / "seal.json"
    weights = sha(training_dir / "model.pt")
    need(
        read(trained)["model_sha256"] == read(seal)["model"] == weights,
        "NBA model and prediction seal mismatch",
    )
    return dict(verification=proof, trained=sha(trained), model=weights, seal=sha(seal))


def execute(args):
    if args.action == "verify":
        return readiness.verify(args.evidence, args.output)
    if args.action == "train":
        need(args.authorize_train, "NBA training requires explicit authorization")
    else:
        need(
            args.authorize_test, "NBA official testing requires explicit authorization"
        )
    proof = readiness.require_verified(args.verification)
    spec, plan, pairs = matrix.load()
    if args.action == "train":
        training.train(output=args.output, device=args.device, authorize_train=True)
        need(
            readiness.require_verified(args.verification) == proof,
            "Verify receipt changed",
        )
        save(
            args.output / "run.json",
            dict(verification=proof, trained=sha(args.output / "trained.json")),
        )
        return args.output / "trained.json"
    trained = sha(args.training_dir / "trained.json")
    need(
        read(args.training_dir / "run.json")
        == dict(verification=proof, trained=trained),
        "NBA training and verified plan mismatch",
    )
    if args.action == "predict":
        reader = partial(training.native_clip, split="test", authorize_test=True)
        seal = recognition.predict(
            training_dir=args.training_dir,
            output=args.output,
            plan=plan,
            pairs=pairs,
            feature_provider=matrix.provider(reader, "test"),
            device=args.device,
            authorize_test=True,
        )
        binding = _binding(args.training_dir, args.output, proof)
        need(
            binding["trained"] == trained
            and readiness.require_verified(args.verification) == proof,
            "Prediction inputs changed",
        )
        save(args.output / "run.json", binding)
        return seal
    binding = _binding(args.training_dir, args.predictions, proof)
    need(
        binding == read(args.predictions / "run.json"), "NBA prediction record changed"
    )
    return recognition.score(
        predictions=args.predictions,
        output=args.output,
        plan=plan,
        pairs=pairs,
        authorize_test=True,
        seed=spec["bootstrap_seed"],
    )


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("verify", "train", "predict", "score"):
        p = actions.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
        if name == "verify":
            p.add_argument("--evidence", type=Path, required=True)
            continue
        p.add_argument("--verification", type=Path, required=True)
        if name in ("train", "predict"):
            p.add_argument("--device", default="cuda:0")
        if name == "train":
            p.add_argument("--authorize-train", action="store_true")
        else:
            p.add_argument("--training-dir", type=Path, required=True)
            p.add_argument("--authorize-test", action="store_true")
        if name == "score":
            p.add_argument("--predictions", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(execute(parse()))
