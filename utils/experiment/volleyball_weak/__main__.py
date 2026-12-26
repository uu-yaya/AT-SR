"""独立接入入口。不提供训练、正式测试或选档命令。"""

import argparse
import re
import yaml

from utils.io import need, sha
from utils.experiment.inputs.weight_evidence import LEVELS
from .archive import ARCHIVE, DATA, EXPERIMENT, ROOT, install
from .roster import ARCHIVE_SHA, roster


def protocol():
    cfg = yaml.safe_load((EXPERIMENT / "experiment.yaml").read_bytes())
    need(
        cfg["id"] == "atsr-volleyball-weak-inputs-v1"
        and cfg["dataset"] == "volleyball-weak"
        and cfg["phase"] == "training_observations"
        and cfg["official_test_allowed"] is False
        and cfg["training_allowed"] is False
        and cfg["selected_quantile"] is None
        and cfg["pad_threshold"] is None
        and cfg["align_person_by_slot"] is False
        and cfg["pair_by"] == ["video", "anchor", "frame"]
        and cfg["recognition_xy_channels"] == 2
        and cfg["quantiles"] == list(LEVELS)
        and cfg["upstream"] == "config/volleyball-weak/mpgcn.yaml"
        and cfg["split"] == {s: len(v) for s, v in roster().items()},
        "Unexpected WS-0 settings",
    )
    windows = {"FS-20": dict(frames=20, offsets=[-10, 10], source="volleyball_hrnet")}
    for key, start, stop, frames in [
        ("WS-41", 0, 41, 41),
        ("WS-20", 10, 30, 41),
        ("WS-20-inner", 10, 30, 20),
    ]:
        windows[key] = dict(
            frames=stop - start, indices=[start, stop], assignment_frames=frames
        )
    need(cfg["windows"] == windows, "Unexpected frame/assignment context")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["import", "stats", "verify"])
    parser.add_argument("--run", required=True, help="新批次名称，写入本实验 workdir")
    args = parser.parse_args()
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", args.run), "Invalid run ID")
    base = EXPERIMENT / "workdir" / args.run
    need(base.resolve() == base and base.is_relative_to(ROOT), "Unexpected run path")
    protocol()
    if args.step == "import":
        need(sha(ARCHIVE) == ARCHIVE_SHA, "Unexpected upstream ZIP")
        install(ARCHIVE, DATA, base / "import")
        print(base / "import/archive.json")
    elif args.step == "stats":
        from .study import run

        run(base / "import", base / "train")
        print(base / "train/receipt.json")
    else:
        from .verify import verify

        print(verify(base))


if __name__ == "__main__":
    main()
