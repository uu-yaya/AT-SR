"""用同一开发片段核验公开识别入口，保存可独立复算的逐类分数与回执。"""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import yaml

from atsr import repair_window
from atsr.recognition import forward, load_model, predict_window
from atsr.recognizers.profiles import artifact, default_mpgcn
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph
from tests.frozen_features import four_streams
from tests.verify_paired_experiment import cli, write
from utils.experiment.config import Experiment
from utils.experiment.new_experiment import create
from utils.io import bits, observed, read, save, sha
from utils.readers.volleyball import Volleyball

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "3-81940"
MODEL = "mpgcn_epoch50"


class PlaceholderReader(Volleyball):
    """只改变指定开发片段的掩码和占位编码，球、姿态来源及轨迹顺序沿用读取器。"""

    def read(self, name):
        clip = super().read(name)
        valid = observed(clip.xy)
        occupied = valid.any(axis=(0, 2))
        xy = clip.xy.copy()
        if self.cfg["scenario"] == "wrist":
            valid[:, :, 9] = False
        elif self.cfg["scenario"] == "slot":
            valid[:, 0] = False
            occupied[0] = False
        elif self.cfg["scenario"] == "gaps":
            valid[:, 0, 3] = False
            valid[9, 0, 9] = valid[5, 0, 5] = False
            xy[[8, 10], 0, 9] = [[-10, 7], [10, -7]]
        else:
            raise ValueError(self.cfg["scenario"])
        if self.cfg["encoding"] == "zero":
            xy[~valid] = 0
        return replace(clip, xy=xy, observed=valid, occupied=occupied)


def make_experiment(out, scenario, encoding):
    path = create(out / f"{scenario}-{encoding}", ROOT, SAMPLE, "official_train")
    spec = yaml.safe_load(path.read_bytes())
    ds = yaml.safe_load((path.parent / spec["dataset"]).read_bytes())
    ds.update(adapter="dev_placeholders", scenario=scenario, encoding=encoding)
    if scenario == "gaps":
        del ds["id"]
    write(path.parent / "dataset.yaml", ds)
    spec["dataset"] = "dataset.yaml"
    mp = yaml.safe_load((path.parent / spec["recognizers"][0]).read_bytes())
    mp["device"] = "cpu"
    write(path.parent / "mpgcn.yaml", mp)
    spec["recognizers"][0] = "mpgcn.yaml"
    example = yaml.safe_load((ROOT / "experiments/examples/paired-volleyball.yaml").read_bytes())
    spec["comparisons"] = example["comparisons"]
    if (scenario, encoding) != ("wrist", "finite"):
        spec["recognizers"] = spec["recognizers"][:1]
        del spec["comparisons"]["composer_original"]
    write(path, spec)
    return path


def check_case(path, network, env):
    case = path.parent
    exp = Experiment.read(path)
    clip = PlaceholderReader(exp).read(SAMPLE)
    snapshot = [a.copy() for a in (clip.xy, clip.observed, clip.occupied, clip.ball)]
    cli(path, "atsr-inputs", "--experiment", path, env=env)
    cli(path, "atsr-predict", "--experiment", path, "--run-name", "check", env=env)
    run = case / "workdir/check"
    meta = read(run / "run.json")
    pred = read(run / "predictions.json")
    rows = {r["method"]: r for r in pred["rows"] if r["model"] == MODEL}
    shared, = meta["shared"]
    assert len(pred["rows"]) == (5 if len(exp.models) == 2 else 3)
    for row in pred["rows"]:
        stage = "input" if row["method"] == "input" else "repaired"
        assert row["coordinate_sha256"] == shared["coordinate_sha256"][stage]
        model = next(m for m in exp.models if m["id"] == row["model"])
        times = clip.select(model)
        assert row["ball_sha256"] == bits(clip.ball[times])
        if "boxes" in model["requires"]:
            assert row["boxes_sha256"] == bits(clip.boxes[times])
    adapter = "mpgcn.dataset.atsr_feeders/volleyball.py"
    assert meta["implementation_sha256"][adapter] == sha(ROOT / "models/mpgcn/dataset/atsr_feeders/volleyball.py")
    with np.load(run / SAMPLE / "original/coordinates.npz") as coords:
        np.testing.assert_array_equal(coords["observed"], clip.observed)
        np.testing.assert_array_equal(coords["occupied"], clip.occupied)
        assert np.all(coords["input"][~clip.observed] == 0)
        if exp.dataset["scenario"] == "gaps":
            assert coords["remaining"][:, 0, 3].all()
            assert coords["recovered"][9, 0, 9] and not coords["remaining"][9, 0, 9]
            np.testing.assert_array_equal(coords["repaired"][9, 0, 9], [0, 0])
            assert coords["recovered"][5, 0, 5]
            expected = (clip.xy[4, 0, 5] + clip.xy[6, 0, 5]) / 2
            np.testing.assert_array_equal(coords["repaired"][5, 0, 5], expected)
    methods = {}
    for method, arm in (("U", "input"), ("Full", "repaired_rmfm")):
        single = predict_window(clip.xy, clip.ball, network, "cpu", method=method,
                                observed=clip.observed, occupied=clip.occupied)
        row = rows[arm]
        many = np.asarray(row["logits"])
        np.testing.assert_array_equal(single, many)
        assert int(single.argmax()) == row["prediction"]
        methods[method] = dict(logits=many.tolist(), activity=pred["classes"][row["prediction"]],
                               cross_entry_max_abs=float(np.max(abs(single - many))))
        if exp.dataset["encoding"] == "zero":
            # 按历史四路定义独立计算标准零占位输入的全部特征与预测。
            result = repair_window(clip.xy, observed=clip.observed, occupied=clip.occupied)
            xy = result.coordinates if method == "Full" else clip.xy
            remain = result.M_remain[None] if method == "Full" else None
            features = four_streams(xy[None], clip.ball[None], remain, volleyball_graph()).astype(np.float32)
            expected = forward(network, "cpu", features)[0]
            for key, feature in zip("JVBM", features[0], strict=True):
                assert bits(feature) == row["features_sha256"][key]
            np.testing.assert_array_equal(expected, many)
            methods[method]["frozen_feature_logit_max_abs"] = float(np.max(abs(expected - many)))
    for before, after in zip(snapshot, (clip.xy, clip.observed, clip.occupied, clip.ball), strict=True):
        np.testing.assert_array_equal(before, after)
    return dict(methods=methods, invalid_points=int((~clip.observed).sum()),
                nonzero_placeholders=int(np.any(clip.xy[~clip.observed] != 0, axis=-1).sum()),
                seal_sha256=sha(run / "predictions_frozen.json"), adapter_sha256=meta["implementation_sha256"][adapter],
                input_identity=meta["input_versions"]["original"]["identity"],
                coordinate_sha256=shared["coordinate_sha256"], rows=len(pred["rows"]))


def score_sealed(run, source, *, with_origin):
    seal = sha(run / "predictions_frozen.json")
    pred = read(run / "predictions.json")
    sample = pred["rows"][0]["sample"]
    frame = sample.split("-")[1] + ".jpg"
    activity = next(line.split()[1] for line in source.read_text().splitlines() if line.split()[0] == frame)
    labels = run.parent.parent / "labels.csv"
    labels.write_text(f"sample,label\n{sample},{pred['classes'].index(activity.replace('-', '_'))}\n")
    args = ["--annotation-source", source] if with_origin else []
    cli(labels, "atsr-score", run, "--labels", labels, *args)
    result = read(run.parent.parent / "results" / (run.name + ".json"))
    assert seal == result["seal_sha256"] == sha(run / "predictions_frozen.json")
    assert result["labels_sha256"] == sha(labels)
    origin = result["label_provenance"]
    meta = read(run / "run.json")
    dataset_hash = meta["config_sha256"][meta["experiment"]["dataset"]]
    assert origin["dataset_config_sha256"] == dataset_hash
    assert origin["dataset_id"] == (meta["dataset"].get("id") or f"sha256:{dataset_hash}")
    assert origin["csv"]["sha256"] == sha(labels)
    if with_origin:
        assert origin["annotation_sources"] == [dict(path=str(source.resolve()), sha256=sha(source))]
    else:
        assert origin["source_status"] == "原始标注来源未提供" and not origin["annotation_sources"]
    for name, digest in result["implementation_sha256"].items():
        assert sha(ROOT / name) == digest
    assert set(result["implementation_sha256"]) == {
        "utils/experiment/scoring/score.py", "utils/experiment/scoring/recognition.py",
        "utils/experiment/scoring/coordinates.py", "utils/readers/anatomy.py", "utils/io.py",
    }
    version, = result["rows"]
    pairs = [p for model in version["models"].values() for p in model["comparisons"]]
    assert all(p["n"] == 1 and p["seal_sha256"] == seal and p["input_identity"] == version["identity"] for p in pairs)
    return dict(seal_sha256=seal, dataset_id=origin["dataset_id"], labels_sha256=sha(labels),
                label_source=origin["source_status"],
                source_sha256=[s["sha256"] for s in origin["annotation_sources"]],
                implementation_sha256=result["implementation_sha256"], comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-run", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plugin = out / "dev_reader-1.dist-info"
    plugin.mkdir()
    (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: dev-reader\nVersion: 1\n")
    (plugin / "entry_points.txt").write_text(
        "[atsr.readers]\ndev_placeholders = tests.verify_recognition_contract:PlaceholderReader\n")
    sys.path.insert(0, str(out))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(out), str(ROOT), str(ROOT / "models"),
                                                       os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    ds = yaml.safe_load((ROOT / "config/datasets/volleyball_group.yaml").read_bytes())
    native = artifact(ROOT, ds, "raw_root")
    blind = out / "blind-input"
    for filename in (ds["pose_file"], ds["ball_file"], ds["boxes_file"]):
        relative = Path(filename.format(video=3, clip=81940))
        (blind / relative).parent.mkdir(parents=True, exist_ok=True)
        (blind / relative).symlink_to(native / relative)
    env["ATSR_VOLLEYBALL_RAW"] = str(blind)
    torch.set_num_threads(1)
    weight = artifact(ROOT, default_mpgcn(), "weight")
    network, _ = load_model(weight, "cpu")
    cases = {}
    for scenario in ("wrist", "slot"):
        pair = {}
        for encoding in ("zero", "finite"):
            path = make_experiment(out, scenario, encoding)
            pair[encoding] = check_case(path, network, env)
        differences = {}
        for method in ("U", "Full"):
            zero, finite = (np.asarray(pair[k]["methods"][method]["logits"]) for k in ("zero", "finite"))
            np.testing.assert_array_equal(zero, finite)
            differences[method] = float(np.max(abs(zero - finite)))
        count = 240 if scenario == "wrist" else 340
        assert pair["zero"]["nonzero_placeholders"] == 0 and pair["finite"]["nonzero_placeholders"] == count
        cases[scenario] = dict(encodings=pair, cross_encoding_max_abs=differences)
    gaps = check_case(make_experiment(out, "gaps", "zero"), network, env)
    annotations = native / "videos/3/annotations.txt"
    dual = score_sealed(out / "wrist-finite/workdir/check", annotations, with_origin=True)
    assert len(dual["comparisons"]) == 4
    gaps["scoring"] = score_sealed(out / "gaps-zero/workdir/check", annotations, with_origin=False)
    legacy = args.legacy_run.resolve()
    old_sha = sha(legacy / "predictions_frozen.json")
    copy = out / "legacy/workdir" / legacy.name
    shutil.copytree(legacy, copy)
    (copy.parent / "inputs").symlink_to(legacy.parent / "inputs", target_is_directory=True)
    old_spec = read(copy / "run.json")["experiment"]
    registered_seal = read(ROOT / "docs/migration/issue-17/acceptance.json")["prediction_seals"][
        "P5_s1/workdir/off/predictions_frozen.json"]
    assert old_sha == registered_seal and old_spec["samples"] == ["3-25020"] and "comparisons" not in old_spec
    old = score_sealed(copy, annotations, with_origin=False)
    assert old["seal_sha256"] == old_sha == sha(legacy / "predictions_frozen.json")
    assert [(p["baseline"], p["candidate"]) for p in old["comparisons"]] == [("input", "repaired")] * 2
    save(out / "acceptance.json", dict(sample=SAMPLE, device="cpu", batch=network.atsr_batch_size,
                                       weight_sha256=sha(weight), cases=cases, gaps=gaps, dual=dual, legacy=old))


if __name__ == "__main__":
    main()
