"""Generation, blind prediction and post-freeze scoring for Volleyball."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    for stage in ("generate", "predict", "score", "run", "replay-f1", "replay-predictions"):
        p = subs.add_parser(stage)
        p.add_argument("--run", type=Path, required=True)
        if stage in ("generate", "run"):
            for name in ("human", "ball", "roster"):
                p.add_argument("--"+name, type=Path, required=True)
            p.add_argument("--profile", choices=("development", "official"), default="development")
        if stage in ("predict","run"):
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--device", choices=("cpu","mps","cuda"))
        if stage in ("score","run"):
            p.add_argument("--labels", type=Path, required=True, help="CSV with sample and label, in sealed order")
        if stage in ("score","replay-f1","replay-predictions"):
            p.add_argument("--output", required=stage.startswith("replay-"), type=Path)
        if stage != "generate":
            p.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage != "generate" and args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage == "run":
        common = ["--run", str(run)]
        def child(stage, flags):
            subprocess.run([sys.executable, "-m", "experiments.f1.cli", stage, *common, *map(str,flags)], check=True)
        child("generate", ["--human",args.human,"--ball",args.ball,"--roster",args.roster,"--profile",args.profile])
        child("predict", ["--weights",args.weights,"--workers",args.workers] + (["--device",args.device] if args.device else []))
        child("score", ["--labels",args.labels,"--workers",args.workers])
        return
    if args.stage == "generate":
        from .generate_inputs import generate
        generate(run,args.human,args.ball,args.roster,args.profile)
        return
    os.environ.update(ATSR_EVAL_RUN=str(run), ATSR_WORKERS=str(args.workers))
    if args.stage == "predict":
        from atsr.access import install_blind_guard
        install_blind_guard(run/"evaluation_only", run/"scores")
        os.environ["ATSR_WEIGHTS"] = str(args.weights.resolve())
        if args.device:
            os.environ["ATSR_DEVICE"] = args.device
        from . import coordinates, predict
        coordinates.run()
        predict.run()
        return
    out = args.output.resolve() if args.output else run
    archive = (run/"receipts/delivery_validation.json").exists()
    if out != run and (out.is_relative_to(run) or run.is_relative_to(out)):
        parser.error("复算目录与原运行目录应分别保存")
    if out == run and (archive or args.stage.startswith("replay-")):
        parser.error("历史正式实验只能复算至独立目录")
    if out != run and out.exists() and any(out.iterdir()):
        parser.error("新复算目录需要为空")
    os.environ["ATSR_SCORE_OUTPUT"] = str(out)
    if args.stage.startswith("replay-"):
        from .replay import audit_source, compare
        record = audit_source(run)
        labels = run/"scores/scored_roster.csv"
    else:
        labels = args.labels.resolve()
    os.environ["ATSR_SCORE_LABELS"] = str(labels)
    if args.stage == "replay-predictions":
        from . import bootstrap, recognition_score
        from .context import SCORE, SCORE_RECEIPTS
        SCORE.mkdir(parents=True, exist_ok=True)
        SCORE_RECEIPTS.mkdir(parents=True, exist_ok=True)
        recognition_score.run()
        bootstrap.run()
    else:
        from . import score
        score.run()
    if args.stage.startswith("replay-"):
        compare(run, out, record, recognition_only=args.stage == "replay-predictions")


if __name__ == "__main__":
    main()
