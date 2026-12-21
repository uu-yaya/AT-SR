"""合成逐轮记录。写封和显式重载均不连接标签，也不执行训练。"""

import json
from uuid import uuid4
import torch
from utils.io import need, save, sha
from .. import mpgcn_series as spec
from ..inputs.build import fingerprint
from ..mpgcn_validation import ticket
from .handoff import only
from .mpgcn_validation import batch, compare_tail


def predict(net, public, sizes):
    need(
        not net.training and not torch.is_grad_enabled(),
        "Probe must be in evaluation mode",
    )
    x = torch.tensor(public["inputs"], dtype=torch.float32)
    x = torch.cat([x, torch.arange(len(x), dtype=x.dtype)[:, None]], dim=1)
    rows: list[dict] = []
    for size in sizes:
        indices = slice(len(rows), len(rows) + size)
        direct, tail = batch(net, public["members"][indices], x[indices], sizes[0])
        rows.extend(direct)
    need(len(rows) == len(public["members"]) and tail is not None, "Incomplete round")
    compare_tail(direct, tail, 0.0)
    return dict(rows=rows, padded_tail=tail)


def issue(source, *, scenario, out):
    head = spec.header(uuid4().hex, scenario)
    src = source.absolute()
    need(
        src.parent.name == "public"
        and src.name == head["public_id"] + ".json"
        and src.resolve() == src,
        "Expected synthetic public input",
    )
    with only(src):
        public = json.loads(src.read_bytes())
        need(fingerprint(public) == head["public_id"], "Synthetic input differs")
    rows = []
    for epoch in range(1, head["epochs"] + 1):
        with only(src), torch.inference_mode():
            net = spec.Probe(scenario, epoch).eval()
            state = spec.checkpoint(net, head, epoch)
            result = predict(net, public, head["sizes"])
            need(state == spec.checkpoint(net, head, epoch), "Validation changed state")
        model = out / f"state-{epoch:02d}.json"
        path = out / f"round-{epoch:02d}.json"
        save(model, state)
        digest = sha(model)
        save(path, dict(meta=spec.metadata(head, epoch, digest), **result))
        rows.append(dict(epoch=epoch, state=digest, prediction=sha(path)))
    index = out / "series.json"
    save(index, dict(header=head, rounds=rows))
    return dict(
        series=str(index),
        series_sha256=sha(index),
        header=head,
        entries=len(rows) * len(public["members"]),
    )


def reload(source, *, series_sha256, epoch, out=None):
    head, rounds = spec.manifest(source, series_sha256)
    need(type(epoch) is int and 1 <= epoch <= head["epochs"], "Invalid epoch")
    row = rounds[epoch - 1]
    snapshot, record = spec.fetch(source.absolute().parent, head, row)
    with only(source.absolute()), torch.inference_mode():
        net = spec.restore(snapshot, head, epoch)
        result = predict(net, ticket(), head["sizes"])
        need(
            spec.checkpoint(net, head, epoch) == snapshot,
            "Reloaded model changed during evaluation",
        )
        need(
            fingerprint(dict(meta=record["meta"], **result)) == fingerprint(record),
            f"Epoch {epoch}: replay differs from sealed predictions",
        )
    return dict(
        run=head["run"],
        epoch=epoch,
        state_sha256=row["state"],
        prediction_sha256=row["prediction"],
        series_sha256=series_sha256,
        compared=len(result["rows"]),
        max_abs=0.0,
        parameters=list(snapshot["parameters"]),
        buffers=list(snapshot["buffers"]),
    )
