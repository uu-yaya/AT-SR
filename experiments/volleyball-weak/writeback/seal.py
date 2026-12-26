"""只读 WS-3 公开输入和已封存 PAD 判定，逐方案封存稀疏写回记录。"""

import subprocess
import platform
import numpy as np
from ws_trace import trace, table
from ws_sor import ARMS, paths, setup, candidates, public_index, load_public
from utils.io import sha, need, now, save


def predict(xy, alarms, score, can, cuts):
    count = len(xy)
    need(
        xy.shape == (count, 41, 12, 17, 2) and alarms.shape == (4, count, 37, 12, 17),
        "Invalid WS-41 batch",
    )
    # 每份输入的缺失、尺度和拒检状态单独计算。各槽之间不共享时间帧或骨段。
    keys = (
        "raw",
        "observed",
        "explicit_missing",
        "temporary",
        "left_frame",
        "right_frame",
        "filled",
        "can",
        "score",
    )
    fields = {k: [] for k in (*keys, "scale")}
    for i, frame in enumerate(xy):
        state = trace(frame)
        need(
            not state["reject"]
            and np.array_equal(state["score"], score[i], equal_nan=True)
            and np.array_equal(state["can"], can[i]),
            "Detector state changed",
        )
        for key in fields:
            fields[key].append(state[key])
    z = {k: np.concatenate(fields[k], axis=1) for k in keys}
    z["scale"] = np.concatenate(fields["scale"])
    data = []
    for k, flags in enumerate(alarms):
        alarm = np.zeros_like(z["observed"])
        alarm[2:-2] = flags.transpose(1, 0, 2, 3).reshape(37, -1, 17)
        part = candidates(z, alarm, cuts[k])
        t, p, j = part["idx"].T
        part["idx"] = np.column_stack((np.full_like(t, k), p // 12, t, p % 12, j))
        need(
            flags[p // 12, t - 2, p % 12, j].all() and len(t) == int(flags.sum()),
            "Unexpected keys",
        )
        data.append(part)
    return {k: np.concatenate([item[k] for item in data]) for k in data[0]}


def run(work):
    cfg = setup()
    index = public_index()
    folder = work / "sealed"
    work.mkdir()
    folder.mkdir()
    save(work / "protocol.json", cfg)
    rows = []
    for i, item in enumerate(index):
        data = predict(*load_public(i, item, cfg["grid"]))
        file = folder / f"{i:04d}.npz"
        with file.open("xb") as writer:
            np.savez(writer, **data)
        rows.append(
            dict(
                index=i,
                sha256=sha(file),
                alarms=len(data["idx"]),
                accepted=int(data["accepted"].sum()),
            )
        )
        if i % 50 == 0 or i + 1 == len(index):
            print(now(), i + 1, flush=True)
    need(setup() == cfg and index == public_index(), "Sources changed during writeback")
    table(work / "sealed.csv", rows)
    save(
        work / "seal.json",
        dict(
            time=now(),
            git_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=platform.python_version(),
            numpy=np.__version__,
            clips=len(rows),
            versions=len(cfg["versions"]),
            arms=list(ARMS),
            protocol=sha(work / "protocol.json"),
            files=sha(work / "sealed.csv"),
            private_read=False,
            labels_used=False,
            ofmr=False,
            training=False,
            test=False,
        ),
    )


if __name__ == "__main__":
    run(paths()[0])
