"""只做训练集特征及描述统计。两个来源按片段、约定的相对帧号对齐，不连接人物槽位。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import csv

import numpy as np

from utils.experiment.inputs.population import detail_arrays
from utils.io import need, now, save, sha, bits
from utils.readers.anatomy import COCO
from utils.readers.volleyball_batch import decode
from .archive import DATA, ROOT, protect
from utils.experiment.inputs.weight_evidence import thresholds, LEVELS
from functools import lru_cache
from .native import read_clip, window, COMMON
from .probe import probe
from .roster import REFERENCE, checked, register, reference, roster
from .statistics import aggregate


@lru_cache(maxsize=1)
def _training_keys():
    return frozenset(roster()["train"])


def paired(video, anchor, archive, fs):
    need(f"{video}-{anchor}" in _training_keys(), "Expected a registered training pair")
    ball = f"volleyball_ball_annotation/{video}/{anchor}.txt"
    full = decode(
        int(anchor),
        checked(REFERENCE, f"joints/{video}/{anchor}.pickle", fs),
        checked(REFERENCE, ball, fs),
    )
    weak = read_clip(DATA, video, anchor, hashes=archive)
    need(
        np.array_equal(full["ball"], weak.ball)
        and np.array_equal(full["frames"], full["ball_frames"][COMMON]),
        f"Frame/ball mismatch: {video}-{anchor}",
    )
    return full, weak


def _stream(train, archive, cache, writer, fs_d):
    fs = reference()
    for ix, key in enumerate(train, 1):
        full, weak = paired(*key.split("-"), archive, fs)
        w = window(weak)
        short = window(weak, reassign=True)
        # 固定上游轨迹编号。按片段比较裁窗前后重分配，不能把同槽差异解释为换人。
        np.savez(
            cache / (key + ".npz"),
            pose=w.pose,
            ids=w.ids,
            ambiguous=w.ambiguous,
            inner_pose=short.pose,
            inner_ids=short.ids,
        )
        f = detail_arrays(full["xy"], full["observed"], COCO)
        d = f["D"][f["estimate"]]
        d.tofile(fs_d)
        writer.writerow(
            [
                key,
                int(full["frames"][0]),
                int(full["frames"][-1]),
                bits(weak.pose),
                bits(weak.ids),
                bits(weak.ball),
                int(full["observed"].sum()),
                int(full["occupied"].sum()),
                len(d),
                int(
                    np.count_nonzero(
                        np.any(w.pose[..., :2] != short.pose[..., :2], axis=(2, 3))
                    )
                ),
                int(np.count_nonzero(w.ids != short.ids)),
            ]
        )
        if ix % 250 == 0:
            print(f"Verified training windows: {ix}/{len(train)}", flush=True)
        yield key, weak.pose, weak.ids, weak.ambiguous


def _cached(train, cache, prefix):
    for key in train:
        with np.load(cache / (key + ".npz"), allow_pickle=False) as f:
            yield key, f[prefix + "pose"], f[prefix + "ids"], f["ambiguous"]


def _reference_summary(out, file):
    with (out / "pairing.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def total(field):
        return sum(int(r[field]) for r in rows)

    need(
        [r["sample_id"] for r in rows] == roster()["train"], "Different training clips"
    )
    d = np.fromfile(file, dtype=np.float64)
    need(len(d) == total("fs_d") and len(d) > 0, "Missing reference deviations")
    q = np.quantile(d, [0.5, 0.95, 0.999], method="linear")
    q[2] = thresholds(d)[LEVELS.index("P99.9")]
    return dict(
        clips=len(rows),
        observed=total("fs_observed"),
        centers_d=len(d),
        native=total("fs_slots_observed") * 20 * 17 - total("fs_observed"),
        D=dict(p50=q[0], p95=q[1], p999=q[2], above_p999=int((d > q[2]).sum())),
        common_frames=[-10, 9],
        ball_frames_checked_per_clip=41,
        ws_reassignment=dict(
            clips_with_xy_change=sum(int(r["different_xy_slots"]) > 0 for r in rows),
            changed_xy_slots=total("different_xy_slots"),
            changed_id_slots=total("different_id_slots"),
            slot_frames=len(rows) * 20 * 12,
        ),
    )


def sources():
    src = sorted(Path(__file__).parent.glob("*.py"))
    src.extend(
        ROOT / p
        for p in [
            "models/mpgcn/reader/pose_reassign.py",
            "models/mpgcn/reader/volleyball_weak_reader.py",
            "models/mpgcn/dataset/volleyball_feeder.py",
            "utils/io.py",
            "utils/readers/volleyball_roster.py",
            "utils/readers/volleyball_inventory.py",
            "utils/readers/volleyball_clips.json",
            "utils/experiment/inputs/population.py",
            "utils/experiment/inputs/weight_evidence.py",
            "utils/readers/anatomy.py",
            "config/volleyball-weak/mpgcn.yaml",
            "utils/readers/volleyball_batch.py",
            "models/mpgcn/dataset/utils.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "experiments/volleyball-weak/experiment.yaml",
        ]
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in src}


def run(import_dir: Path, out: Path):
    protect(out, import_dir)
    src = sources()
    groups, members = register(import_dir)
    train = groups["train"]
    out.mkdir(parents=True, exist_ok=False)
    save(out / "split.json", groups)
    need(
        sha(out / "split.json")
        == "f843b3adf21f29ded8b165dd980ba30652a161a5bfa9dbc91b69eeabfe8c5578",
        "Unexpected training and held-out split",
    )
    save(out / "probe.json", probe(DATA, *train[0].split("-"), hashes=members))
    with TemporaryDirectory(dir=out) as tmp:
        cache = Path(tmp)
        fs_path = cache / "fs_D.f64"
        with (
            (out / "pairing.csv").open("x", newline="", encoding="utf-8") as stream,
            fs_path.open("xb") as fs_d,
        ):
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "sample_id",
                    "first",
                    "last",
                    "pose_sha256",
                    "ids_sha256",
                    "ball_sha256",
                    "fs_observed",
                    "fs_slots_observed",
                    "fs_d",
                    "different_xy_slots",
                    "different_id_slots",
                ]
            )
            aggregate(
                _stream(train, members, cache, writer, fs_d),
                out / "WS-41",
                check_stability=True,
            )
        comp = _reference_summary(out, fs_path)
        save(out / "FS-20.json", comp)
        for name, prefix in [("WS-20", ""), ("WS-20-inner", "inner_")]:
            aggregate(_cached(train, cache, prefix), out / name, check_stability=True)
    recorded = sorted(out.rglob("*"))
    need(src == sources(), "Code changed during analysis")
    record = dict(
        scope="training_observations_only",
        verified_at=now(),
        labels_used=False,
        test_evaluated=False,
        training_started=False,
        frozen=False,
        selected_quantile=None,
        source_receipt_sha256=sha(import_dir / "archive.json"),
        source_code=src,
        paired_clips=comp["clips"],
        split_sizes={k: len(v) for k, v in groups.items()},
        files={str(p.relative_to(out)): sha(p) for p in recorded if p.is_file()},
    )
    save(out / "receipt.json", record)
    return record
