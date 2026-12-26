"""在 WS-2 已核验的训练分数上补齐 WS-41 四个检测器的全局 0.4% 档。"""

import argparse
import json

import numpy as np
import yaml
import fit
from ws_trace import EXPERIMENT, location, rows
from utils.experiment.predict.pad_components import ABLATIONS
from utils.io import need, read, save, sha, verify_files

SOURCE = "ws-pad-20261226"
TARGET = EXPERIMENT / "results/ws-components-20261227"
ORIGINAL = "3be91223298d32be0fadf6c9b82ffb3db34b8b606c07c7f6e743a655cf5cd021"


def calibrate():
    src, previous = location(SOURCE), location(SOURCE, "results")
    need(sha(previous / "receipt.json") == ORIGINAL, "WS-2 receipt changed")
    receipt = read(previous / "receipt.json")
    verify_files(previous, receipt["outputs"])
    need(
        sha(src / "trace.json") == receipt["trace_sha256"]
        and sha(fit.__file__) == receipt["fit_sha256"]
        and receipt["training_only"]
        and not receipt["labels_used"],
        "Unverified WS-2 scores",
    )
    videos, totals = fit.validate(src)
    anchors = {"PAD": rows(previous / "global.csv")}
    components = rows(previous / "components.csv")
    for key in ABLATIONS:
        anchors[key] = [r for r in components if r["removed"] == key]
    selection = EXPERIMENT / "scg/selection.yaml"
    pad = yaml.safe_load(selection.read_bytes())["pad"]
    need(pad["alpha"] == 0.004 and pad["method"] == "G", "Unexpected PAD target")
    entries = {}
    for key in ("PAD", *ABLATIONS):
        scores, joint, domain, counts = fit.collect(src, videos, totals, key)
        chosen, reference = fit.curves(scores, [4, 5], totals["domain"])
        (anchor,) = [r for r in anchors[key] if float(r["alpha"]) == 0.005]
        need(
            all(float(anchor[k]) == value for k, value in reference.items()),
            f"{key} failed WS-2 calibration replay",
        )
        entries[key] = dict(
            unit="pixel" if key == "ScaleNorm" else "torso_length", **chosen, **counts
        )
        del scores, joint
    need(entries["PAD"]["threshold"] == pad["threshold"], "G004 differs from WS-5")
    return dict(
        schema="atsr.ws41.components.v1",
        split="train",
        videos=len(videos),
        clips=sum(int(v["clips"]) for v in videos),
        frames=41,
        source_receipt=ORIGINAL,
        script=sha(__file__),
        selection=sha(selection),
        numpy=np.__version__,
        labels_used=False,
        model_training=False,
        cutoff_rule="linear, strict >, common can, nonpeaks zero except PeakFilter",
        reproduced_alpha_005=True,
        detectors=entries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = TARGET / "calibration.json"
    data = calibrate()
    if args.verify:
        need(read(path) == data, "WS-41 recalibration differs")
    else:
        TARGET.mkdir(exist_ok=False)
        save(path, data)
        (TARGET / "SHA256SUMS").write_text(f"{sha(path)}  {path.name}\n")
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
