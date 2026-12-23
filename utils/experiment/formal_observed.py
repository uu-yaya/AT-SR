"""F10。对 28 组上游、99 份模型输入，复核公开观测、片段顺序和批次摘要。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import numpy as np
from utils.io import need, sha, bits, save
from . import formal_features as f
from .inputs.build import fingerprint
from .pad_contract import checked_json

ANCHOR = "b733ef7b878b709c222fe77692ca0587e23a6b92c54eb1f9ba7dd3318ee9c42d"
SHAPE = (4, 4, 20, 216, 1)


def index(x):
    i = checked_json(x / "network-input/index.json", ANCHOR)
    m, groups = f.plan(x)
    a, b = set(m["4.4"]), set(m["4.5"])
    need(
        i["protocol"] == f.FREEZE
        and i["allocation"] == m
        and i["count"] == 99 * 1337
        and set(i["pins"]) == set(groups)
        and (len(a), len(b - a), len(b), len(a - b), len(a & b)) == (72, 27, 43, 56, 16)
        and a | b == set(m["all"]),
        "Wrong allocation",
    )
    return i


def member(x, i, name):
    method, c, d = i["allocation"]["all"][name]
    k = f.pairs.version_key(c, d)
    directory = x / "network-input" / k
    seal = checked_json(directory / "seal.json", i["pins"][k])
    entry = seal["methods"][name]
    need(
        seal["key"] == k and entry["file"] == fingerprint(name) + ".raw",
        "Wrong input file",
    )
    return dict(tokens=seal["tokens"], sha256=entry["sha256"]), directory / entry[
        "file"
    ]


def batches(a):
    need(a.shape == (1337, *SHAPE) and a.dtype == np.dtype("<f4"), "Unexpected input")
    for i in range(0, len(a), 16):
        b = a[i : i + 16]
        if len(b) < 16:
            b = np.concatenate([b, np.repeat(b[-1:], 16 - len(b), axis=0)])
        yield b


def check(x, k):
    i = index(x)
    pin = f.verify(x, k, i["pins"][k])
    folder = x / "network-input" / k
    s = checked_json(folder / "seal.json", pin)
    methods = f.plan(x)[1][k]
    _, c, d = i["allocation"]["all"][methods["AT-SR"]]
    need(set(s["methods"]) == set(methods.values()), "Different scope")
    with gzip.open(folder / "trace.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    for token, r, o in zip(
        s["tokens"], rows, f.pairs.iter_public(x / "pairs", "test", c, d), strict=True
    ):
        need(
            r["token"] == token == o["token"]
            and r["window"] == bits(o["xy"])
            and r["observed"] == bits(o["observed"])
            and r["ball"] == bits(o["ball"][10:30])
            and set(r["methods"]) == set(methods),
            "Public feature trace drift",
        )
    output = {}
    for m, name in methods.items():
        pub, path = member(x, i, name)
        arr = np.memmap(path, dtype="<f4", mode="r", shape=(1337, *SHAPE))
        need(
            path.resolve() == path
            and path.stat().st_size == arr.nbytes
            and pub["sha256"] == bits(arr),
            "Invalid feature bytes",
        )
        hashes = [bits(a) for a in arr]
        need(
            hashes == [r["methods"][m]["features"] for r in rows],
            "Member fingerprint differs",
        )
        output[name] = dict(
            public=fingerprint(pub),
            rows=fingerprint(hashes),
            physical_input=[bits(b) for b in batches(arr)],
        )
    return output


def verify(x):
    i = index(x)
    with ProcessPoolExecutor(max_workers=2) as executor:
        blocks = list(executor.map(check, [x] * 28, i["pins"]))
    docs = {k: v for b in blocks for k, v in b.items()}
    need(set(docs) == set(i["allocation"]["all"]), "Missing proof")
    return dict(input_sha256=ANCHOR, source=sha(Path(__file__)), entries=docs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    x = parser.parse_args().root.resolve()
    evidence = verify(x)
    path = x / "network-proof.json"
    if path.exists():
        need(json.loads(path.read_bytes()) == evidence, "Review differs")
    else:
        save(path, evidence)
        path.chmod(0o400)
    print("99 x 1337 input proofs", sha(path))


if __name__ == "__main__":
    main()
