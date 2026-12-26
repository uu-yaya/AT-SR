"""只读公开二维坐标和训练阈值，先封存逐点判定，再开放评分。"""

import numpy as np
from independent import check_native
from ws_trace import trace, table, rows
from ws_validation import paths, verify_protocol, VERSIONS
from utils.io import read, need, sha, save, now


def predict(frames, cuts):
    need(
        frames.shape == (len(VERSIONS), 41, 12, 17, 2) and frames.dtype == np.float64,
        "Expected full WS-41 public inputs",
    )
    blocks = []
    for xy in frames:
        z = trace(xy)
        check_native(xy, z)
        blocks.append({k: z[k] for k in ("score", "peak", "can", "reject")})
    sealed = {k: np.stack([b[k] for b in blocks]) for k in blocks[0]}
    # 只有峰值可能报警，分数原样封存。每个窗口单独打包，7548 位补齐到字节。
    v, t, m, j = np.nonzero(sealed["peak"])
    flags = sealed["score"][v, t, m, j] > cuts[:, j]
    alarms = np.zeros((len(cuts), len(frames), 37, 12, 17), dtype=bool)
    alarms[:, v, t, m, j] = flags
    sealed["alarm_bits"] = np.packbits(
        alarms.reshape(len(cuts), len(frames), -1), axis=-1, bitorder="little"
    )
    return sealed


def run(work):
    cfg = verify_protocol(work)
    entries = read(work / "inputs.json")
    index = work / "public.csv"
    need(
        sha(index) == entries["files"]["public.csv"]
        and sha(work / "protocol.json") == entries["files"]["protocol.json"],
        "Input index mismatch",
    )
    public = rows(index)
    need(
        [r["index"] for r in public] == list(map(str, range(cfg["clips"]))),
        "Wrong public order",
    )
    cuts = np.array([np.broadcast_to(r["threshold"], 17) for r in cfg["arms"]])
    need(cuts.shape == (27, 17), "Wrong threshold grid")
    target = work / "sealed"
    target.mkdir()
    records = []
    for i, pub in enumerate(public):
        src = work / "public" / f"{i:04d}.npy"
        need(sha(src) == pub["sha256"], "Public input changed")
        data = predict(np.load(src, allow_pickle=False), cuts)
        out = target / f"{i:04d}.npz"
        with out.open("xb") as stream:
            np.savez(stream, **data)
        records.append(
            dict(index=i, sha256=sha(out), rejected=int(data["reject"].sum()))
        )
        if i % 100 == 0 or i == len(public) - 1:
            print(now(), i + 1, flush=True)
    table(work / "sealed.csv", records)
    save(
        work / "seal.json",
        dict(
            time=now(),
            predict_sha256=sha(__file__),
            protocol_sha256=sha(work / "protocol.json"),
            input_sha256=sha(work / "inputs.json"),
            sealed_sha256=sha(work / "sealed.csv"),
            windows=len(records) * len(VERSIONS),
            independent_windows=len(records) * len(VERSIONS),
            arms=len(cuts),
            rejected=sum(r["rejected"] for r in records),
            bitorder="little",
            bits_per_window=37 * 12 * 17,
            private_read=False,
            labels_used=False,
        ),
    )


if __name__ == "__main__":
    run(paths()[0])
