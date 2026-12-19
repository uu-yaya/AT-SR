"""Volleyball 原始核验。严格入口不沿用历史读取的补尾和可选球规则。"""

from dataclasses import replace
from pathlib import Path
import inspect
import hashlib
import json
import pickle
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np

from utils.io import observed, sha
from .anatomy import COCO, joint_names
from .volleyball import Volleyball

from .volleyball_inventory import registration, inventory, file_status, TEST


def pose_counts(xy, valid):
    finite = np.isfinite(xy).all(axis=-1)
    slots = valid.sum(axis=(0, 2))
    active = slots > 0
    tracks = valid[:, active].sum(axis=0)
    native = int((finite[:, active] & ~valid[:, active]).sum())
    return dict(
        native_rate=native / int(active.sum() * 340) if active.any() else None,
        unavailable=np.argwhere(~valid & active[None, :, None]).tolist(),
        slots=slots.tolist(),
        observed=int(slots.sum()),
        native=native,
        F=int((~finite[:, active]).sum()),
        empty_F=int((~finite[:, ~active]).sum()),
        trajectories=[
            int((tracks == 0).sum()),
            int(((tracks > 0) & (tracks < 20)).sum()),
            int((tracks == 20).sum()),
        ],
    )


class VolleyballSource:
    batch_config = ("config/volleyball/p0-batches.yaml", "d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039")

    @staticmethod
    def validate_config(cfg):
        # 历史读取器会合并 clip_roster。核验入口只接受未经合并的独立来源清单。
        if "clip_roster" in cfg:
            raise ValueError("clip_roster cannot override the P0 registration")
        Volleyball.validate_config(cfg)
        if joint_names(cfg) != COCO:
            raise ValueError("Volleyball joint_names must follow the original COCO17 order")
        expected = {
            "units": "pixels",
            "layout": "COCO17",
            "frame_offsets": [-10, 10],
            "person_ids": list(range(12)),
            "ball_first_offset": -20,
            "ball_frame_count": 41,
            "classes": [
                "r_set",
                "l_set",
                "r_spike",
                "l_spike",
                "r_pass",
                "l_pass",
                "r_winpoint",
                "l_winpoint",
            ],
            "pose_file": "joints/{video}/{clip}.pickle",
            "ball_file": "volleyball_ball_annotation/{video}/{clip}.txt",
        }
        for name, value in expected.items():
            if cfg.get(name) != value:
                raise ValueError(f"Volleyball protocol conflict: {name}")
        required = {"human_xy", "observed", "occupied", "frame_ids", "person_ids", "joint_types", "ball_xy"}
        if not required.issubset(cfg["fields"]) or cfg.get("stride", 1) != 1:
            raise ValueError("Incompatible source fields or stride")
        videos = cfg["splits"]
        if (
            set(videos) != {"official_test", "official_train"}
            or sorted(videos["official_test"]) != sorted(TEST)
            or sorted(videos["official_train"]) != sorted(set(range(55)) - TEST)
        ):
            raise ValueError("Official video membership differs")

    def __init__(self, cfg, root, directory, options):
        from mpgcn.reader.volleyball_reader import VolleyBall_Reader

        self.root, self.registry, self.synthetic = registration(cfg, root, directory, options)
        self.code = {
            k.__module__: sha(Path(inspect.getfile(k)))
            for k in (VolleyballSource, VolleyBall_Reader, registration, Volleyball)
        }
        self.registry_sha = (
            sha(directory / options["fixture"]) if self.synthetic else self.registry["version"]
        )
        self.splits = options["splits"]
        self.version = self.registry["version"]
        self.restored: dict = {}
        cfg = dict(cfg, raw_root=str(self.root), raw_root_env="", fields=["human_xy", "ball_xy"])
        self.exp = Volleyball(SimpleNamespace(dataset=cfg, root=root, models=[]))
        self.train = VolleyBall_Reader(self.root, None)

    def observation_mask(self, sample, xy, errors):
        valid = observed(xy)
        explicit = self.registry.get("observed", {}).get(sample)
        if explicit is not None:
            mask = np.asarray(explicit)
            if mask.shape != valid.shape or mask.dtype != bool:
                errors["mask"] = ["expected 20 x 12 x 17 boolean"]
            else:
                conflicts = np.argwhere(mask & (xy == 0).all(axis=-1))
                if conflicts.size:
                    errors["mask"] = conflicts.tolist()
                valid &= mask
        return valid

    def inspect(self, split, sample):
        video, a = sample.split("-")
        pose = self.root / "joints" / video / (a + ".pickle")
        ball = self.root / "volleyball_ball_annotation" / video / (a + ".txt")
        frames = list(range(int(a) - 10, int(a) + 10))
        errors: dict[str, list] = {}
        result = dict(sample=sample, video=int(video), split=split, label_key=sample, frames=frames, errors=errors)
        sources = {
            k: file_status(self.root, str(p.relative_to(self.root)), self.registry["hashes"])
            for k, p in [("human", pose), ("ball", ball)]
        }
        result["sources"] = sources
        result["complete"] = False
        try:
            if sources["human"]["status"] != "read":
                raise ValueError(sources["human"]["status"])
            with pose.open("rb") as stream:
                raw = pickle.load(stream, encoding="latin1")
            mapping = self.registry.get("slot_ids", {}).get(sample, {})
            joints = raw_rows(raw, frames, mapping, result)
            if joints is None:
                raise ValueError("incomplete frame or slot binding")
            result["complete"] = True
            xy = joints[..., :2]
            valid = self.observation_mask(sample, xy, errors)
            result.update(pose_counts(xy, valid))
        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            EOFError,
            AttributeError,
            ImportError,
            IndexError,
            OverflowError,
            pickle.UnpicklingError,
        ) as e:
            errors["pose"] = [str(e)]
            if sources["human"]["status"] == "read":
                sources["human"]["status"] = "failed"
        try:
            if sources["ball"]["status"] != "read":
                raise ValueError(sources["ball"]["status"])
            lines = ball.read_text().splitlines()
            if len(lines) != 41:
                errors["ball"] = [dict(expected=41, rows=len(lines))]
            points = []
            for row, line in enumerate(lines):
                try:
                    x, y = map(int, line.split())
                    points.append((x, y))
                except ValueError:
                    errors.setdefault("ball", []).append(dict(row=row, frame=int(a) - 20 + row, raw=line))
            if "ball" not in errors:
                track = np.array(points, dtype=np.int64)[10:30]
                result.update(ball=track.tolist(), missing_ball=np.flatnonzero(~observed(track)).tolist())
        except (ValueError, OSError, OverflowError) as e:
            errors["ball"] = [str(e)]
        result["complete"] &= "ball" not in errors
        if "ball" in errors and sources["ball"]["status"] == "read":
            sources["ball"]["status"] = "failed"
        if not errors:
            try:
                self.check_alignment(sample, pose, ball, frames, joints, track, result)
            except (
                OSError,
                TypeError,
                KeyError,
                IndexError,
                ValueError,
                EOFError,
                pickle.UnpicklingError,
            ) as exc:
                errors["alignment"] = [str(exc)]
        for key in ("human", "ball"):
            if not result.get("alignment", {}).get(key, True):
                errors.setdefault(key, []).append("training/experiment mismatch")
        human_ok = not (set(errors) - {"ball"})
        result["ready"] = dict(
            human=human_ok, ball="ball" not in errors and "alignment" not in errors, paired=not errors
        )
        return result

    def check_alignment(self, sample, pose, ball, frames, joints, track, result):
        a = pose.stem
        xy = joints[..., :2]
        if result.get("restored"):
            with TemporaryDirectory() as directory:
                copy = Path(directory)
                (copy / pose.name).write_bytes(pickle.dumps(dict(zip(frames, joints))))
                human, obj = self.train.read_pose(copy, ball.parent, a)
                cfg = dict(self.exp.cfg, pose_file=str(copy / pose.name))
                clone = Volleyball(SimpleNamespace(dataset=cfg, root=self.root, models=[]))
                clip = clone.read(sample)
                self.restored[sample] = replace(
                    clip,
                    sources={
                        **clip.sources,
                        "pose": result["sources"]["human"]["sha256"],
                        "slot_registry": hashlib.sha256(json.dumps(self.registration,sort_keys=True,allow_nan=False).encode()).hexdigest() if self.synthetic else self.registry_sha,
                    },
                )
        else:
            human, obj = self.train.read_pose(pose.parent, ball.parent, a)
            clip = self.exp.read(sample)
        result["alignment"] = dict(
            human=np.array_equal(joints, human[10:30])
            and np.array_equal(joints[..., 2], clip.joint_types)
            and (
                result.get("restored") is not None
                or clip.sources["pose"] == result["sources"]["human"]["sha256"]
            )
            and np.array_equal(xy, clip.xy)
            and np.array_equal(clip.frames, frames)
            and np.array_equal(clip.persons, np.arange(12)),
            ball=np.array_equal(track, obj[10:30, 0, :2])
            and np.array_equal(track, clip.ball)
            and clip.sources["ball"] == result["sources"]["ball"]["sha256"],
        )

    @staticmethod
    def feature_versions():
        from .volleyball_features import feature_versions

        return feature_versions()

    @staticmethod
    def check_window(xy, observed, occupied, ball):
        from .volleyball_features import check_window

        return check_window(xy, observed, occupied, ball)

    def human_record(self, record):
        """统计只依赖已核验人体，球文件失效时也可独立重读。"""
        sample = record["sample"]
        ref = record["sources"]["human"]
        path = self.root / ref["path"]
        if not record["ready"]["human"] or sha(path) != ref["sha256"]:
            raise ValueError(f"{sample}: unverified skeleton")
        with path.open("rb") as stream:
            raw = pickle.load(stream, encoding="latin1")
        errors: dict = {}
        mapping = self.registry.get("slot_ids", {}).get(sample, {})
        joints = raw_rows(raw, record["frames"], mapping, {"errors": errors})
        if joints is None or errors:
            raise ValueError(f"{sample}: invalid skeleton {errors}")
        xy = joints[..., :2].astype(np.float64)
        valid = self.observation_mask(sample, xy, errors)
        if errors or any(record[k] != v for k, v in pose_counts(xy, valid).items()):
            raise ValueError(f"{sample}: observation mismatch")
        return int(sample.split("-")[0]), xy, valid, joint_names(self.exp.cfg)

    @property
    def registration(self):
        """公共版本与名册决定边界，只绑定所取划分的文件、掩码和补槽。"""
        if not self.synthetic:
            return None
        result = {k: v for k, v in self.registry.items() if k != "raw_root"}
        others = {
            item
            for split, items in result["roster"].items()
            if split not in self.splits
            for item in items
        }
        videos = {item.split("-")[0] for item in others}
        result["hashes"] = {
            k: v
            for k, v in result["hashes"].items()
            if len(Path(k).parts) != 3 or Path(k).parts[1] not in videos
        }
        for name in ("observed", "slot_ids"):
            if name in result:
                result[name] = {
                    k: v for k, v in result[name].items() if k not in others
                }
        return result

    def members(self):
        """给出已登记的片段身份，不从生成结果推断预期成员。"""
        for split in self.splits:
            for sample in self.registry["roster"][split]:
                video, anchor = sample.split("-")
                yield split, int(video), int(anchor)

    def for_splits(self, splits):
        from copy import copy

        sub = copy(self)
        sub.splits = [s for s in self.splits if s in splits]
        sub.restored = {}
        return sub

    def source_differences(self, ledger):
        """沿用原始双路核验，另按独立的生成记录复查每个来源摘要。"""
        data = self.scan()
        roster = {(r["split"], r["sample"]): r for r in ledger.values()}
        for row in data["records"]:
            split, sample = row["split"], row["sample"]
            entry = roster.get((split, sample))
            if entry is None:
                yield dict(
                    split=split,
                    sample=sample,
                    resource="partition",
                    expected="registered clip",
                    actual=sample,
                )
                continue
            for role, field in (("human", "pose"), ("ball", "ball")):
                info = row["sources"][role]
                expected = entry["sources"][field]
                if not row["ready"][role] or info.get("sha256") != expected:
                    yield dict(
                        split=split,
                        sample=sample,
                        resource=role,
                        expected=expected,
                        actual=info,
                        errors=row["errors"],
                    )
        for split, issues in data["issues"].items():
            for reason, details in issues.items():
                role = reason.split("_")[0]
                if role not in {"human", "ball", "labels"}:
                    role = "labels" if role == "label" else "partition"
                yield dict(
                    split=split,
                    resource=role,
                    field=reason,
                    expected="complete",
                    actual=details,
                )
            for role, details in data["unassigned"].items():
                yield dict(
                    split=split,
                    resource=role,
                    field="unassigned",
                    expected=[],
                    actual=details,
                )

    def clips(self, *, on_error=None):
        """仅从两路核验通过的原始记录交接，重读时再校验文件身份。"""
        result = self.scan()
        if not result["ok"]:
            exc = ValueError(
                f"Blocked source {result['status']}. Inspect --audit-raw before retrying."
            )
            if on_error is None:
                raise exc
            on_error(None, None, None, exc)
        for r in result["records"]:
            name = r["sample"]
            if not r["ready"]["paired"]:
                video, anchor = map(int, name.split("-"))
                on_error(
                    r["split"], video, anchor, ValueError(f"Invalid source: {name}")
                )
                continue
            clip = self.restored.pop(name) if r.get("restored") else self.exp.read(name)
            if (
                clip.sources["pose"] != r["sources"]["human"]["sha256"]
                or clip.sources["ball"] != r["sources"]["ball"]["sha256"]
            ):
                raise ValueError(f"{name}: changed since verification")
            # 0 档不计入原生缺失，不能根据其明细倒推完整观测掩码。
            conflicts: dict = {}
            valid = self.observation_mask(name, clip.xy, conflicts)
            if conflicts or valid.sum(axis=(0, 2)).tolist() != r["slots"]:
                raise ValueError(f"{name}: slot coverage differs")
            yield (
                r["split"],
                int(name.split("-")[0]),
                replace(clip, observed=valid, occupied=valid.any(axis=(0, 2))),
            )

    def scan(self):
        self.restored.clear()
        roster = self.registry["roster"]
        issues, labels, unassigned = inventory(
            self.root, self.registry, self.splits, self.synthetic, self.exp.cfg["classes"]
        )
        status, records, coverage = {}, [], {}
        for split in self.splits:
            problems = issues[split]
            names = list(dict.fromkeys(roster[split]))
            batch = [self.inspect(split, name) for name in names]
            records.extend(batch)
            coverage[split] = dict(
                clips=len(batch),
                videos=len({s.split("-")[0] for s in names}),
                requested=len(roster[split]),
                aligned=sum(bool(r.get("alignment")) and all(r["alignment"].values()) for r in batch),
            )
            label_ok = not {"labels", "label_sources", "label_rows"}.intersection(problems)
            identity = not {"cross_video", "duplicate", "size"}.intersection(problems)
            for r in batch:
                if not identity:
                    r["ready"].update(human=False, ball=False, paired=False)
                r["ready"]["labels"] = label_ok
                r["ready"]["paired"] &= label_ok
            ready = {
                key: identity
                and key not in problems
                and key + "_registry" not in problems
                and all(r["ready"][key] for r in batch)
                for key in ("human", "ball")
            }
            ready["labels"] = identity and label_ok
            ready["paired"] = all(ready.values()) and not problems
            status[split] = ready
        return dict(
            coverage=coverage,
            audit_code=self.code,
            synthetic=self.synthetic,
            registry_version=self.registry["version"],
            source_sha256=self.registry_sha,
            reader_version=self.registry["reader"],
            issues=issues,
            unassigned=unassigned,
            labels=labels,
            status=status,
            records=records,
            ok=not unassigned and all(v["paired"] for v in status.values()),
        )


def inspect_fields(joints, frames, errors):
    xy = joints[..., :2]
    for t, m, j in np.argwhere(~np.isfinite(xy).all(axis=-1)).tolist():
        components = [name for name, x in zip("xy", xy[t, m, j]) if not np.isfinite(x)]
        errors.setdefault("human", []).append(dict(frame=frames[t], slot=m, joint=j, components=components))
    for t, m, j in np.argwhere(joints[..., 2] != np.arange(17)).tolist():
        if not np.any(joints[t, m]):
            continue  # 已登记格式允许整行全零
        errors.setdefault("type", []).append(
            dict(frame=frames[t], slot=m, joint=j, value=str(joints[t, m, j, 2]))
        )


def raw_rows(raw, frames, mapping, result):
    errors = result["errors"]
    if not isinstance(raw, dict):
        raise ValueError("expected pose dictionary")
    keys = [k for k in raw if isinstance(k, (int, np.integer)) and not isinstance(k, bool)]
    if len(keys) != len(raw) or set(keys) != set(frames):
        errors["frames"] = [dict(expected=frames, actual=[str(k) for k in raw])]
    rows, readable = [], []
    for f in frames:
        if f not in keys:
            continue
        # 混合列表由 NumPy 自动推断会把同一帧所有数值提升为字符串。
        try:
            values = raw[f] if isinstance(raw[f], np.ndarray) else np.asarray(raw[f], dtype=object)
        except (ValueError, TypeError) as exc:
            errors.setdefault("slots", []).append(dict(frame=f, reason=str(exc)))
            continue
        if values.ndim != 3 or values.shape[1:] != (17, 3):
            errors.setdefault("slots", []).append(dict(frame=f, shape=list(values.shape)))
            continue
        if values.dtype.kind not in "iuf":
            numeric = np.full(values.shape, np.nan)
            for index, value in np.ndenumerate(values):
                if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                    numeric[index] = value
            values = numeric
        ids = mapping.get(str(f))
        if len(values) != 12 or ids is not None:
            if (
                not isinstance(ids, list)
                or len(ids) != len(values)
                or any(type(i) is not int or i not in range(12) for i in ids)
                or len(set(ids)) != len(ids)
            ):
                errors.setdefault("slots", []).append(dict(frame=f, rows=len(values), ids=ids))
                continue
            expanded = np.zeros((12, 17, 3), dtype=values.dtype)
            expanded[ids] = values
            values = expanded
            result.setdefault("restored", []).append(dict(frame=f, original_slots=ids))
        rows.append(values)
        readable.append(f)
    if not rows:
        return None
    joints = np.stack(rows)
    inspect_fields(joints, readable, errors)
    if "frames" in errors or "slots" in errors:
        return None
    return joints
