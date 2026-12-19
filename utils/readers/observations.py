"""按独立清单读取合成观测，核验文件及扰动前槽位。"""

from pathlib import Path

import numpy as np
import zlib

from atsr.recognizers.profiles import verify
from utils.io import observed, read
from .clip import Clip, frame_offsets


class RegisteredObservations:
    synthetic = True

    def __init__(self, directory: Path, options: dict, cfg: dict):
        self.root = directory
        self.persons = np.asarray(cfg["person_ids"])
        self.offsets = np.asarray(frame_offsets(cfg))
        data = read(directory / options["observations"])
        # 文件位置不属于片段身份。保留未请求划分及公共版本，用于区分局部与全局故障。
        self.registration = dict(
            data,
            roster={
                split: [{k: v for k, v in row.items() if k != "file"} for row in rows]
                for split, rows in data["roster"].items()
            },
        )
        self.changed_splits: set[str] = set()
        self.version = data["version"]
        if not isinstance(self.version, str):
            raise ValueError("Invalid data version")
        self.records = []
        seen = set()
        assigned: dict[int, str] = {}
        splits = options["splits"]
        if not splits or len(set(splits)) != len(splits) or not set(splits) <= data["roster"].keys():
            raise ValueError("Expected unique registered splits")
        for split, rows in data["roster"].items():
            if not rows:
                raise ValueError(f"Empty split: {split}")
            for row in rows:
                key = (row["video"], row["anchor"])
                if any(type(i) is not int or i < 0 for i in key) or key in seen:
                    raise ValueError(f"Invalid or repeated registered clip {key}")
                if assigned.setdefault(key[0], split) != split:
                    raise ValueError(f"Source video {key[0]} shared by {assigned[key[0]]} and {split}")
                seen.add(key)
                if split in splits:
                    self.records.append((split, row))
        self.registration["roster"]={s:self.registration["roster"][s] for s in splits}
        for members in self.registration["roster"].values():
            members.sort(key=lambda r:(r["video"],r["anchor"]))
        if not self.version or not self.records:
            raise ValueError("Empty synthetic registration")

    def clips(self, *, on_error=None):
        from zipfile import BadZipFile
        import zlib

        for split, row in self.records:
            try:
                yield from self._read_clip(split, row)
            except (
                ValueError,
                OSError,
                KeyError,
                IndexError,
                TypeError,
                BadZipFile,
                zlib.error,
                EOFError,
            ) as exc:
                if on_error is None:
                    raise
                on_error(split, row["video"], row["anchor"], exc)

    def _read_clip(self, split, row):
        path = self.root / row["file"]
        verify(path, row["sha256"])
        a, v = row["anchor"], row["video"]
        with np.load(path, allow_pickle=False) as f:
            xy, valid, slots = f["xy"], f["observed"], f["occupied"]
            if (
                xy.ndim != 4
                or xy.shape[-1] != 2
                or xy.shape[:2] != (len(self.offsets), len(self.persons))
                or xy.dtype.kind not in "iuf"
                or not np.isfinite(xy).all()
                or valid.shape != xy.shape[:-1]
                or valid.dtype != bool
                or np.any(valid & ~observed(xy))
                or slots.dtype != bool
                or not np.array_equal(slots, valid.any(axis=(0, 2)))
                or f["persons"].dtype.kind not in "iu"
                or f["frames"].dtype.kind not in "iu"
                or not np.array_equal(f["persons"], self.persons)
                or not np.array_equal(f["frames"], a + self.offsets)
                or f["ball"].shape != (len(xy), 2)
                or not np.isfinite(f["ball"]).all()
            ):
                raise ValueError(f"Invalid registered observations for {v}-{a}")
            yield (
                split,
                v,
                Clip(
                    f"{v}-{a}",
                    a,
                    f["frames"],
                    f["persons"],
                    xy,
                    None,
                    f["ball"],
                    None,
                    {"fixture": row["sha256"]},
                    valid,
                    slots,
                ),
            )

    def check_registration(self, prior, *, diagnose):
        import json

        def signature(data):
            return json.dumps(data, sort_keys=True, allow_nan=False)

        current = self.registration

        def shared(data):
            return {k: v for k, v in data.items() if k != "roster"}

        if (
            signature(shared(current)) != signature(shared(prior))
            or current["roster"].keys() != prior["roster"].keys()
        ):
            raise ValueError("Changed observations registration or data version")
        self.changed_splits = {
            s
            for s, rows in current["roster"].items()
            if signature(rows) != signature(prior["roster"][s])
        }
        if self.changed_splits and (
            not diagnose or not self.changed_splits <= {s for s, _ in self.records}
        ):
            raise ValueError("Changed observations roster")

    def members(self):
        """给出已登记的片段身份，不从生成结果推断预期成员。"""
        for split, row in self.records:
            yield split, row["video"], row["anchor"]

    def for_splits(self, splits):
        from copy import copy

        subset = copy(self)
        subset.records = [(s, r) for s, r in self.records if s in splits]
        return subset

    def source_differences(self, ledger):
        """损坏的合成包只用于诊断。逐字段核对两路来源，不从其中恢复坐标。"""
        from zipfile import BadZipFile
        from utils.io import bits, sha

        roster = {(r["split"], r["video"], r["anchor"]): r for r in ledger.values()}
        for split in sorted(self.changed_splits):
            yield dict(
                split=split,
                resource="partition",
                expected="registered roster",
                actual="modified roster",
            )
        for split, row in self.records:
            path = self.root / row["file"]
            key = split, row["video"], row["anchor"]
            prior = roster.pop(key, None)
            if prior is None:
                yield dict(
                    split=split,
                    resource="partition",
                    expected="registered clip",
                    actual=list(key),
                )
                continue
            expected = prior["sources"]["fixture"]
            try:
                actual = sha(path)
                if expected == actual == row["sha256"]:
                    continue
                found = False
                with np.load(path, allow_pickle=False) as saved:
                    for field, descriptor in prior["fields"].items():
                        a = saved[field] if field in saved else None
                        value = (
                            None
                            if a is None
                            else dict(
                                dtype=a.dtype.str, shape=list(a.shape), sha256=bits(a)
                            )
                        )
                        if value != descriptor:
                            found = True
                            role = (
                                "ball"
                                if field == "ball"
                                else "mapping"
                                if field in ("persons", "frames")
                                else "human"
                            )
                            yield dict(
                                split=split,
                                sample=prior["sample"],
                                resource=role,
                                field=field,
                                expected=descriptor,
                                actual=value,
                            )
                if not found:
                    yield dict(
                        split=split,
                        sample=prior["sample"],
                        resource="source",
                        expected=expected,
                        actual=actual,
                    )
            except (
                KeyError,
                OSError,
                ValueError,
                EOFError,
                BadZipFile,
                zlib.error,
            ) as exc:
                yield dict(
                    split=split,
                    sample=prior["sample"],
                    resource="source",
                    expected=expected,
                    actual=str(exc),
                )
        for key in roster:
            yield dict(
                split=key[0], resource="partition", expected=list(key), actual=None
            )
