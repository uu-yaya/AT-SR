"""Check the actual wheel contents before installing a migration build."""
import argparse
from configparser import ConfigParser
from pathlib import Path
from zipfile import ZipFile


def verify_wheel(path):
    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
        retired = sorted(name for name in names if name.startswith(("evaluation/", "experiments/")))
        legacy = {"utils/" + stem + ".py" for stem in (
            "volleyball_archive", "prepare_mpgcn_source", "prepare_mpgcn_data",
            "prepare_composer_assets", "prepare_composer_stats")}
        retired += sorted(names & legacy)
        if retired:
            raise ValueError(f"Retired paths in {path.name} ({len(retired)}): {retired[:5]}")
        required = {"utils/readers/volleyball_clips.json", "atsr/pipeline.py", "utils/experiment/inputs/build.py", "utils/experiment/scoring/score.py", "mpgcn/model/MPGCN/nets.py"}
        required.update("utils/prepare/" + path + ".py" for path in (
            "volleyball/import_dataset", "mpgcn/prepare_source", "mpgcn/build_arrays",
            "composer/prepare_model", "composer/build_training_stats"))
        if missing := required - names:
            raise ValueError(f"Missing implementation in {path.name}: {sorted(missing)}")
        (entry_points,) = (name for name in names if name.endswith(".dist-info/entry_points.txt"))
        config = ConfigParser()
        config.read_string(wheel.read(entry_points).decode())
        commands = set(config["console_scripts"])
        if "atsr-evaluate" in commands or not {"atsr-repair", "atsr-predict", "atsr-inputs", "atsr-score"} <= commands:
            raise ValueError(f"Unexpected console scripts in {path.name}: {sorted(commands)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    path = parser.parse_args().wheel
    verify_wheel(path)
    print(f"Verified {path.name}")
