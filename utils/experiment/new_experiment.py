"""Create an editable, single-clip engineering example for an experiment."""

import argparse
import os
from pathlib import Path

import yaml


def create(directory, project, sample, split):
    directory, project = Path(directory).resolve(), Path(project).resolve()

    def relative(path):
        source = project / path
        if not source.is_file():
            raise FileNotFoundError(source)
        return os.path.relpath(source, directory)

    spec = dict(
        schema="atsr.experiment.v2",
        project_root=os.path.relpath(project, directory),
        dataset=relative("config/datasets/volleyball_group.yaml"),
        repair=relative("atsr/resources/volleyball/atsr_1.0.0.yaml"),
        recognizers=[
            relative("config/recognizers/" + name + ".yaml")
            for name in ("mpgcn_epoch50", "composer_original")
        ],
        split=split,

        conditions=[dict(id="original", seed=42, operations={})],
        methods=["input", "repaired"],
        model_controls={"mpgcn_volleyball": ["repaired_rmfm"]},
        metrics=["top1", "mpca", "confusion", "paired_flips", "coordinates"],
        keep_features=False,
        debug={"temporary": [], "after_offsets": []},
    )
    if sample is not None:
        spec["samples"] = [sample]
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "experiment.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    (directory / "README.md").write_text(
        f"# {sample or split} 工程验收\n\n比较同一批片段的输入与修复坐标在两个识别器上的输出。"
        "类别得分、坐标误差和配对计数用于核验接口。\n"
    )
    return directory / "experiment.yaml"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--sample", help="只读取指定片段，省略时读取整个划分")
    p.add_argument("--split", required=True)
    args = p.parse_args()
    print(create(args.directory, args.project, args.sample, args.split))
