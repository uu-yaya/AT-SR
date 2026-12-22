"""匿名逐方法调用。同版对照可从表 59(a) 和上次比较封存按内容复用。"""

import numpy as np
import torch
from ..recognition_contract import FULL
from utils.io import need, sha
from .. import (
    recognition_comparison as cc,
    recognition_table as spec,
    recognition_evidence as ev,
    recognition_windows as windows,
)
from ..inputs.build import fingerprint as fp
from ..pad_contract import ROOT
from ..scoring import recognition_paths as checks
from . import (
    recognition_table as base,
    recognition_io as io,
    recognition_blind as blind,
    recognition_paths as paths,
)
from .mpgcn_frozen import wire


def group(net, method, items, public, hashes, size, out, shared):
    if method in cc.DIRECT and method != FULL:
        return base.run_group(net, method, items, public, hashes, size, out)
    records = {}
    calls = []
    with io.restricted():
        plans = windows.batches(len(items), size)
    for plan in plans:
        start = plan["start"]
        chunk = items[start : start + plan["actual"]]
        batch = []
        for _, sid in chunk:
            x = base.load(public, sid, hashes[sid])
            with io.restricted():
                if method == FULL:
                    d = base.build(method, x)
                    if sid in shared:
                        # 仅交接本件的 P4 公开上游。前向之前分离，绝不共享得分或标签。
                        shared[sid] = {k: v for k, v in d.items() if k != "features"}
                    batch.append(d)
                elif method == "w/o RMFM":
                    d = shared.pop(sid)
                    if d is None:
                        d = base.build(FULL, x)
                    batch.append(dict(d, features=d["pre"].astype(np.float32)))
                else:
                    batch.append(paths.build(method, x))
        base.infer(net, method, batch, dict(plan, start=0))
        with io.restricted():
            rows = [
                ev.record(method, sid, d, audit=checks.inspect)
                for (_, sid), d in zip(chunk, batch, strict=True)
            ]
            call = dict(
                method=method,
                keys=[k for k, _ in chunk],
                padding=plan["padding"],
                inputs=[r["tensor"] for r in rows],
                outputs=fp([r["scores"] for r in rows]),
            )
        for (k, _), d, r in zip(chunk, batch, rows, strict=True):
            records[k] = dict(r, file=base.store(out, k, d), call=fp(call))
        calls.append(call)
    return records, calls


def reuse(doc, source, digest, public, out, files):
    if source is None:
        need(digest is None, "Unexpected old digest")
        return
    path = source.absolute()
    need(path.name == "seal.json", "Expected prior seal")
    with io.restricted(path):
        old = windows.document(path, digest)
    with io.restricted(*files):
        if old["grant"]["schema"] == spec.SCHEMA:
            ev.header(old, spec.implementation())
            cc.check_generators(old["grant"])
            need(
                old["grant"]["generator"] == doc["grant"]["base_generator"],
                "Prior source generator differs",
            )
        else:
            cc.header(old, doc["version"])
            need(
                old["grant"]["generator"] == doc["grant"]["generator"],
                "Prior generator differs",
            )
        need(
            old["before"] == doc["before"]
            and old["grant"]["admission_sha256"] == doc["grant"]["admission_sha256"],
            "Prior model admission differs",
        )
    jobs = old["ticket"]["jobs"]
    ticket = doc["ticket"]
    selected = {
        i
        for k, j in ticket["jobs"].items()
        if fp(j) == fp(jobs.get(k))
        for i in ev.task_ids(j)
    }
    for ident in sorted(selected):
        r = old["cases"][ident]
        sid = r["input"]
        base.load(public, sid, ticket["windows"][sid])
        item = path.parent / (ident + ".npz")
        with io.restricted(item):
            data = spec.arrays(item, r["file"])
        with io.restricted():
            checks.check_case(old, ident, data)
        doc["cases"][ident] = dict(r, file=base.store(out, ident, data))
        doc["reused"].append(ident)
    if selected:
        doc["previous"] = digest


@io.session()
def predict(source, *, grant_sha256, previous, previous_sha256, out):
    path = source.absolute()
    need(path.name == "grant.json", "Expected a comparison grant")
    public = path.parent / "public"
    with io.restricted(path, public / "ticket.json"):
        grant = windows.document(path, grant_sha256)
        ticket = windows.document(public / "ticket.json", grant["ticket_sha256"])
    with io.restricted(ROOT / base.direct.PROVENANCE):
        files = blind.implementation() + [
            ROOT / p
            for p in (*base.UPSTREAM, *cc.FILES, *cc.BASE_SOURCES, *cc.EXTRA_SOURCES)
        ]
    with io.restricted(*files):
        impl = cc.implementation()
        cc.validate(grant, ticket)
        cc.check_generators(grant)
    doc = dict(
        grant=grant,
        ticket=ticket,
        version=impl,
        cases={},
        computed=[],
        reused=[],
        batches=[],
        previous=None,
        before=ticket["model"],
        after=ticket["model"],
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        reuse(doc, previous, previous_sha256, public, out, files)
        pending = {k: v for k, v in ev.tasks(ticket).items() if k not in doc["cases"]}
        if pending:
            with io.restricted(*files):
                net = blind.initialize()
            need(blind.state(net) == doc["before"], "Wrong model state")
            shared: dict = {s: None for m, s in pending.values() if m == "w/o RMFM"}
            for method in cc.ORDER:
                items = [(k, s) for k, (m, s) in pending.items() if m == method]
                if items:
                    rows, calls = group(
                        net,
                        method,
                        items,
                        public,
                        {s: ticket["windows"][s] for _, s in items},
                        impl["network"]["batch_size"],
                        out,
                        shared if method in (FULL, "w/o RMFM") else {},
                    )
                    doc["cases"].update(rows)
                    doc["computed"].extend(rows)
                    doc["batches"].extend(calls)
            doc["after"] = blind.state(net)
            need(all(not m.training for m in net.modules()), "Network left eval mode")
        with io.restricted(*files):
            cc.header(doc, impl, grant_sha256)
    finally:
        torch.set_num_threads(threads)
    target = out / "seal.json"
    raw = wire(doc)
    with io.output(target):
        with target.open("xb") as f:
            f.write(raw)
    with io.restricted(target):
        digest = sha(target)
    return dict(
        seal=str(target),
        seal_sha256=digest,
        grant_sha256=grant_sha256,
        pieces=len(ticket["jobs"]),
        members=len(ticket["jobs"]) * len(ticket["members"]),
        computed=len(doc["computed"]),
        reused=len(doc["reused"]),
        calls=len(doc["batches"]),
        padding=sum(b["padding"] for b in doc["batches"]),
        formal_eligible=False,
    )
