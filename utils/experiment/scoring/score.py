"""在独立进程中对已封存的实验结果评分。"""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from uuid import uuid4
from tempfile import TemporaryDirectory
import os

import yaml

import numpy as np

from atsr.terminal import add_options, current, terminal
from atsr.recognizers.profiles import digest, verify
from ..config import frame_offsets
from ..inputs.pairing import members
from ..inputs.build import require_common_source, validate_manifest_identity
from utils.io import bits, read, save, verify_files
from .coordinates import coordinate_metrics
from .recognition import measures, paired


def verify_coordinate_bindings(run, setup, rows, inputs):
    models = {model["profile"]["id"]: model for model in setup["recognizers"]}
    dataset = setup["dataset"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample"], row["version"]].append(row)
    spec = setup["experiment"]
    cases = product(spec["samples"], [c["id"] for c in spec["conditions"]])
    for (sample, version), record in zip(cases, setup["shared"], strict=True):
        predictions = grouped[sample, version]
        error = f"Invalid coordinate binding for {sample}/{version}"
        if (record["sample"], record["version"]) != (sample, version):
            raise ValueError(error)
        folder, manifest = inputs[version]
        source = folder / (sample + ".npz")
        verify(source, manifest["files"][sample]["observable"])
        with (
            np.load(source, allow_pickle=False) as shared,
            np.load(run / sample / version / "coordinates.npz", allow_pickle=False) as coords,
        ):
            xy = shared["xy"]
            frames, persons = shared["frames"].tolist(), shared["persons"].tolist()
            if "anchor" in shared:
                anchor = int(shared["anchor"])
                if record["anchor"] != anchor:
                    raise ValueError(f"{error}: anchor")
            else:
                # 迁移前的回执记录了原生帧窗口及其配置的帧偏移量。
                anchor = frames[0] - frame_offsets(dataset)[0]

            for key, expected_ids in (("frames", frames), ("persons", persons)):
                if (
                    record[key] != expected_ids
                    or not np.array_equal(coords[key], expected_ids)
                    or not np.array_equal(shared[key], expected_ids)
                ):
                    raise ValueError(f"{error}: {key}")
            for key in ("observed", "occupied"):
                if key in shared and not np.array_equal(coords[key], shared[key]):
                    raise ValueError(f"{error}: {key}")
            hashes = {}
            for arm in ("input", "repaired"):
                if arm in coords:
                    values = coords[arm]
                    if values.shape != xy.shape:
                        raise ValueError(f"{error}: {arm} shape")
                    hashes[arm] = bits(values)
            expected_arms = {"input", *spec["methods"]}
            if any(spec.get("model_controls", {}).get(m["profile"]["adapter"]) for m in models.values()):
                expected_arms.add("repaired")
            if set(hashes) != expected_arms:
                raise ValueError(f"{error}: sealed skeleton inventory")
            if hashes != record["coordinate_sha256"] or hashes.get("input") != bits(xy):
                raise ValueError(f"{error}: run or shared input digest")
        for row in predictions:
            model = models[row["model"]]
            model_frames = [anchor + offset for offset in frame_offsets(model["profile"])]
            # 旧回执中的两个适配器均按 Volleyball 原生人物槽位编号升序读取。
            model_persons = model.get("person_ids", sorted(persons))
            arm = "input" if row["method"] == "input" else "repaired"
            if (
                row["frames"] != model_frames
                or row["persons"] != model_persons
                or arm not in hashes
                or row["coordinate_sha256"] != hashes[arm]
            ):
                raise ValueError(f"{error}: prediction {row['model']}/{row['method']}")


def validate(run):
    seal = read(run / "predictions_frozen.json")
    if not {"predictions.json", "run.json", "effective.yaml", "run.log"} <= seal["files"].keys():
        raise ValueError("Incomplete prediction seal")
    metadata = {k: seal["files"][k] for k in ("run.json", "effective.yaml", "predictions.json", "run.log")}
    verify_files(run, metadata)
    setup = read(run / "run.json")
    pred = read(run / "predictions.json")
    spec = setup["experiment"]
    effective = yaml.safe_load((run / "effective.yaml").read_bytes())
    if effective != dict(
        experiment=spec,
        dataset=setup["dataset"],
        repair=setup["repair"],
        recognizers=[m["profile"] for m in setup["recognizers"]],
    ):
        raise ValueError("Prediction roster or model configuration differs from effective YAML")
    expected = []
    artifacts = set(metadata)
    for sample, condition in product(spec["samples"], spec["conditions"]):
        version = condition["id"]
        case = Path(sample) / version
        artifacts.add(str(case / "coordinates.npz"))
        for stage, selected in spec.get("debug", {}).items():
            if sample in selected:
                artifacts.add(str(case / (stage + ".npz")))
        for model in setup["recognizers"]:
            profile = model["profile"]
            for arm in spec["methods"] + spec.get("model_controls", {}).get(profile["adapter"], []):
                expected.append((sample, version, profile["id"], arm))
                if spec.get("keep_features", False):
                    artifacts.add(str(case / (profile["id"] + "_" + arm + ".npz")))
    if set(seal["files"]) != artifacts:
        raise ValueError("Inconsistent sealed artifact inventory")
    keys = [(r["sample"], r["version"], r["model"], r["method"]) for r in pred["rows"]]
    if keys != expected or len(set(keys)) != len(keys) or len(keys) != seal["rows"]:
        missing = sorted(set(expected) - set(keys))
        extra = sorted(set(keys) - set(expected))
        raise ValueError(f"Incomplete or misordered prediction matrix (sample/version/model/method): "
                         f"missing={missing[:4]}, unexpected={extra[:4]}")
    if pred["classes"] != setup["dataset"].get("classes", []):
        raise ValueError("Different class order")
    for row in pred["rows"]:
        logits = np.asarray(row["logits"])
        if (
            logits.shape != (len(pred["classes"]),)
            or not np.isfinite(logits).all()
            or logits.argmax() != row["prediction"]
        ):
            raise ValueError("Invalid sealed class scores")
    verify_files(run, {k: seal["files"][k] for k in artifacts - set(metadata)})
    inputs = {}
    conditions = spec["conditions"]
    if set(setup["input_versions"]) != {c["id"] for c in conditions}:
        raise ValueError("Input version coverage differs")
    for condition in conditions:
        version = condition["id"]
        entry = setup["input_versions"][version]
        folder = run.parent / "inputs" / entry["directory"]
        if folder.resolve().parent != (run.parent / "inputs").resolve():
            raise ValueError("Input manifest outside shared directory")
        verify(folder / "manifest.json", entry["manifest_sha256"])
        manifest = read(folder / "manifest.json")
        if manifest["request"].get("schema", 0) >= 4:
            definition = manifest["request"]
            expected_pairing = (dict(rule=spec["pair_groups"][condition["pair_group"]],
                                     members=members(spec, condition)) if "pair_group" in condition else None)
            validate_manifest_identity(manifest)
            if definition.get("pairing") != expected_pairing:
                raise ValueError(f"{version}: inconsistent sealed input provenance")
        if (
            manifest["identity"] != entry["identity"]
            or manifest["request"]["samples"] != spec["samples"]
            or manifest["request"]["condition"] != condition
            or manifest["request"]["dataset"] != setup["dataset"]
            or manifest["request"]["split"] != spec["split"]
            or entry.get("generator") != manifest["request"].get("generator")
        ):
            raise ValueError("Mismatched input identities")
        inputs[version] = folder, manifest
    require_common_source(inputs)
    verify_coordinate_bindings(run, setup, pred["rows"], inputs)
    return setup, pred, inputs


def compare_predictions(spec, metrics, name, version, manifest, arms, y, seal_sha, n):
    condition = manifest["request"]["condition"]
    identity = manifest["identity"]
    # 早期封存记录默认比较 input 与 repaired 两组，当时尚未在配置中声明对照组。
    choices = spec.get("comparisons", {}).get(name, [dict(baseline="input", candidate="repaired")])
    comparisons = []
    for pair in choices:
        left, right = pair["baseline"], pair["candidate"]
        if left not in arms or right not in arms:
            raise ValueError(f"{name}/{version}: missing prediction for {left} -> {right}")
        detail = dict(**pair, model=name, version=version, draw=condition.get("draw"),
                      input_identity=identity, n=n, seal_sha256=seal_sha)
        if "paired_flips" in metrics:
            detail["paired_flips"] = paired(y, arms[left], arms[right])
        if "prediction_changed" in metrics:
            detail["prediction_changed"] = int(np.sum(arms[left] != arms[right]))
        comparisons.append(detail)
    values = {"comparisons": comparisons}
    if len(comparisons) == 1:  # 保留单个对照组的报告字段。
        for field in metrics & {"paired_flips", "prediction_changed"}:
            values[field] = comparisons[0][field]
    return values


def scoring_implementations(group_metrics, metrics):
    names = ["score"]
    if group_metrics:
        names.append("recognition")
    if "coordinates" in metrics:
        names.append("coordinates")
    root = Path(__file__).resolve().parents[3]
    paths = [f"utils/experiment/scoring/{name}.py" for name in names]
    if "coordinates" in metrics:
        paths.extend(("utils/readers/anatomy.py", "utils/io.py"))
    return {name: digest(root / name) for name in paths}


def score(run, labels_path=None, *, annotation_sources=(), rescore=False):
    run = Path(run).resolve()
    if run.parent.name != "workdir" or not run.is_dir():
        raise ValueError("Expected an experiment workdir/<run>")
    results = run.parent.parent / "results"
    results.mkdir(exist_ok=True)
    target = results / (run.name + ".json")
    original = target
    if target.exists() and not rescore:
        raise FileExistsError(target)
    try:
        trace = current.get()
        if trace:
            trace.event("校验预测", run / "predictions_frozen.json")
        setup, pred, inputs = validate(run)
        if trace:
            trace.event("封存校验通过", f"{len(setup['experiment']['samples'])} 个片段 · {len(pred['rows'])} 行预测")
        spec = setup["experiment"]
        metrics = set(spec["metrics"])
        samples = spec["samples"]
        group_metrics = metrics & {"confusion", "top1", "mpca", "paired_flips"}
        y = None
        label_sha = None
        provenance = None
        if group_metrics:
            if labels_path is None:
                raise ValueError("Selected metrics require a sample,label CSV")
            csv_path = Path(labels_path).resolve()
            csv_bytes = csv_path.read_bytes()
            rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"), newline="")))
            labels = {r["sample"]: int(r["label"]) for r in rows}
            if len(labels) != len(rows) or not set(samples) <= labels.keys():
                raise ValueError("Missing or duplicate scoring sample")
            y = np.asarray([labels[s] for s in samples])
            if trace:
                trace.event("评分标签", f"{len(y)} 个已配对样本", csv_path)
            label_sha = hashlib.sha256(csv_bytes).hexdigest()
            sources = [dict(path=str(path), sha256=digest(path))
                       for path in (Path(source).resolve() for source in annotation_sources)]
            dataset_hash = setup["config_sha256"][spec["dataset"]]
            provenance = dict(
                dataset_id=setup["dataset"].get("id") or f"sha256:{dataset_hash}",
                dataset_config_sha256=dataset_hash,
                dataset_adapter=setup["dataset"]["adapter"],
                csv=dict(path=str(csv_path), sha256=label_sha),
                source_status="调用方提供原始标注" if sources else "原始标注来源未提供",
                annotation_sources=sources,
            )
        seal_sha = digest(run / "predictions_frozen.json")
        previous = None
        if rescore:
            original_bytes = original.read_bytes()
            old = json.loads(original_bytes)
            if (old.get("run"), old.get("seal_sha256"), old.get("labels_sha256")) != (
                f"workdir/{run.name}", seal_sha, label_sha
            ):
                raise ValueError("Original report is bound to another run, seal or label file")
            previous = dict(file=original.name, sha256=hashlib.sha256(original_bytes).hexdigest())
            target = results / f"{run.name}-rescore-{uuid4().hex}.json"
        summary = []
        for version, (folder, manifest) in inputs.items():
            entry = dict(version=version, draw=manifest["request"]["condition"].get("draw"), identity=manifest["identity"], models={})
            if "coordinates" in metrics:
                entry["missing_sampling"] = (
                    manifest["request"]["condition"].get("operations", {}).get("missing")
                )
                coordinate_arms = set(spec["methods"])
                if any(
                    spec.get("model_controls", {}).get(m["profile"]["adapter"])
                    for m in setup["recognizers"]
                ):
                    coordinate_arms.add("repaired")
                entry["coordinates"] = {
                    arm: coordinate_metrics(run, samples, version, folder, manifest, arm)
                    for arm in sorted(coordinate_arms)
                }
            for model in setup["recognizers"]:
                name = model["profile"]["id"]
                rows = [r for r in pred["rows"] if r["model"] == name and r["version"] == version]
                arms = {
                    arm: np.array([r["prediction"] for r in rows if r["method"] == arm])
                    for arm in dict.fromkeys(r["method"] for r in rows)
                }
                values: dict[str, object] = {}
                for arm, predictions in arms.items():
                    if group_metrics:
                        m, cm = measures(y, predictions, num_classes=len(pred["classes"]))
                        out = dict(n=m["n"], represented_classes=m["class_count"])
                        if "top1" in metrics:
                            out["top1_pct"] = m["accuracy_pct"]
                        if "mpca" in metrics:
                            out["mpca_pct"] = m["mpca_pct"]
                        if "confusion" in metrics:
                            out["confusion"] = cm.tolist()
                        values[arm] = out
                if metrics & {"paired_flips", "prediction_changed"}:
                    values.update(compare_predictions(spec, metrics, name, version, manifest, arms, y, seal_sha, len(samples)))
                entry["models"][name] = values
            summary.append(entry)
            if trace:
                trace.event("条件评分", version)
                for method, values in entry.get("coordinates", {}).items():
                    trace.event("坐标评分", method,
                                f"缺失恢复 {values['recovered']}/{values['missing_positions']}   "
                                f"背景修改 {values['background_changed']}/{values['background_observations']}")
                for model_id, model_values in entry["models"].items():
                    for method, values in model_values.items():
                        if isinstance(values, dict) and "n" in values:
                            trace.event("识别评分", f"{model_id} · {method}",
                                        "   ".join(f"{k}={v}" for k,v in values.items() if k != "confusion"))
        report = dict(
            run=f"workdir/{run.name}",
            seal_sha256=seal_sha,
            labels_sha256=label_sha,
            label_provenance=provenance,
            implementation_sha256=scoring_implementations(group_metrics, metrics),
            classes=pred["classes"],
            metrics=spec["metrics"],
            rows=summary,
        )
        if previous is not None:
            report["rescore_of"] = previous
        # 预先占用报告发布位置，防止并发评分进程覆盖彼此的报告。
        with TemporaryDirectory(dir=results) as temp:
            staged = Path(temp) / "result.json"
            save(staged, report)
            os.link(staged, target)
    except Exception as exc:
        save(results / f"{run.name}-failure-{uuid4().hex}.json", dict(run=run.name, error=str(exc)))
        raise
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--annotation-source", action="append", type=Path, default=[],
                   help="用于生成评分标签的原始标注文件，可重复指定")
    p.add_argument("--rescore", action="store_true", help="保留原报告，另存同一封存和标签的复算结果")
    p.add_argument("--verify-handoff", type=Path, help="按合成回放私有回执核验封存与评分关联")
    add_options(p)
    args = p.parse_args()
    if args.verify_handoff:
        if not args.labels or args.annotation_source or args.rescore:
            p.error("交接验收使用合成 --labels，不接受原生标注或正式复算")
        from .handoff import join
        try:
            print(join(args.run, args.verify_handoff, args.labels))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            p.error(str(exc))
        return
    with terminal(args) as trace:
        path = score(args.run, args.labels, annotation_sources=args.annotation_source, rescore=args.rescore)
        if trace:
            trace.event("评分已保存", path)
        print(path)


if __name__ == "__main__":
    main()
