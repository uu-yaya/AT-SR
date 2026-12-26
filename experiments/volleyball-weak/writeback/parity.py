"""每个视频按名册取第一段，对照不拼批的原生 SOR，逐条件核对候选与写回。"""

import numpy as np
from utils.experiment.nba.repair import _sor
from utils.io import sha, need, read, save
from ws_trace import rows, trace
from ws_sor import setup, BASE, ROOT, paths, public_index, load_public


def run(work, out):
    cfg = setup()
    need(
        read(out / "audit.json")["verified"] and read(work / "protocol.json") == cfg,
        "Audit first",
    )
    clips = rows(BASE / "private.csv")
    chosen = {}
    for r in clips:
        chosen.setdefault(r["sample_id"].split("-")[0], int(r["index"]))
    need(len(chosen) == 8, "Missing video")
    index = public_index()
    files = rows(work / "sealed.csv")
    windows = points = 0
    for i in chosen.values():
        xy, flags, _, _, cuts = load_public(i, index[i], cfg["grid"])
        src = work / "sealed" / f"{i:04d}.npz"
        need(files[i]["sha256"] == sha(src), "Sparse file changed")
        with np.load(src, allow_pickle=False) as z:
            data = dict(z)
        a, version = data["idx"][:, :2].T
        for v, x in enumerate(xy):
            state = trace(x)
            seen = state["observed"]
            for k, cut in enumerate(cuts):
                alarm = np.zeros_like(seen)
                alarm[2:-2] = flags[k, v]
                part = (a == k) & (version == v)
                need(part.sum() == alarm.sum(), "Alarm count mismatch")
                windows += 1
                points += int(part.sum())
                if not part.any():
                    continue
                st = np.zeros_like(seen, dtype=np.int8)
                st[state["explicit_missing"]] = 1
                st[seen] = 2
                st[2:-2][seen[2:-2]] = 3
                st[2:-2][state["can"]] = 4
                st[alarm] = 5
                # 仅复用原生长度的候选和门控。传入本方案逐报警点阈值，不读取 NBA 数据。
                rec, selected = _sor(
                    state, st, alarm, cut[np.nonzero(alarm)[2]], "AT-SR"
                )
                for name, expected in dict(
                    idx=rec["idx"][:, 1:],
                    candidate=rec["candidate_xy"],
                    accepted=selected,
                    source=rec["source"],
                    ref=rec["ref_frames"],
                    available=rec["available"],
                ).items():
                    value = data[name][part]
                    if name == "idx":
                        value = value[:, 2:]
                    need(
                        np.array_equal(value, expected, equal_nan=True),
                        f"Single-window discrepancy {name}",
                    )
    save(
        out / "parity.json",
        dict(
            verified=True,
            video_first=chosen,
            windows=windows,
            alarms=points,
            code=sha(__file__),
            reference=sha(ROOT / "utils/experiment/nba/repair.py"),
            batch=sha(work / "seal.json"),
        ),
    )


if __name__ == "__main__":
    run(*paths())
