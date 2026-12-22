"""表 59(a) 合成预测。仅以当前方法、当前观测和已核定的模型调用网络。"""

from contextlib import nullcontext
from dataclasses import fields
from mpgcn.dataset.atsr_feeders.volleyball import build_features
import numpy as np
import torch

from atsr.pipeline import repair_window, recognition_features
from utils.io import need, sha
from .mpgcn_frozen import wire
from . import recognition_io as io
from .. import (
    recognition_table as spec,
    recognition_evidence as ev,
    recognition_contract as rc,
)
from .. import recognition_windows as windows, ofmr_contract as p4
from ..inputs.build import fingerprint as fp
from ..inputs.paired_checks import equal
from ..pad_contract import ROOT
from ..scoring.rmfm import dependencies
from . import (
    recognition_blind as blind,
    mpgcn_direct as direct,
    ofmr_upstream,
    ofmr,
    rmfm,
)
from .recognition_io import restricted


# 与已有直接识别共用作者代码和配置。其余仅开放 P4 版本核定文件。
UPSTREAM = """
atsr/msfe/residual_missing_feature_masking.py
atsr/ofmr/boundary_aware_linear_interpolator.py
atsr/ofmr/post_offset_endpoint_sampler.py
atsr/ofmr/residual_missing_tagger.py
atsr/pad/gap_endpoint_indexer.py
atsr/pad/missing_state_parser.py
atsr/pad/temporal_offset_detector.py
atsr/pipeline.py
atsr/point_indices.py
atsr/resources/volleyball/atsr_1.0.0.yaml
atsr/resources/volleyball/parameters.json
atsr/sor/bone_length_consistency_evaluation.py
atsr/sor/independent_temporal_reference_construction.py
atsr/sor/reference_features.py
atsr/sor/selective_candidate_gate.py
utils/experiment/inputs/ofmr_input.py
utils/experiment/inputs/ofmr_source.py
utils/experiment/inputs/pad.py
utils/experiment/inputs/sor.py
utils/experiment/inputs/sor_gates.py
utils/experiment/inputs/sor_handoff.py
utils/experiment/inputs/sor_stage.py
utils/experiment/ofmr_contract.py
utils/experiment/pad_cli.py
utils/experiment/pad_contract.py
utils/experiment/predict/handoff.py
utils/experiment/predict/ofmr.py
utils/experiment/predict/ofmr_upstream.py
utils/experiment/predict/pad.py
utils/experiment/predict/pad_trace.py
utils/experiment/predict/recognition_table.py
utils/experiment/predict/recognition_io.py
utils/experiment/predict/rmfm.py
utils/experiment/predict/sor.py
utils/experiment/predict/sor_blce.py
utils/experiment/predict/sor_candidates.py
utils/experiment/predict/sor_gates.py
utils/experiment/predict/sor_stage.py
utils/experiment/recognition_table.py
utils/experiment/sor_evidence.py
""".split()


def build(method, x):
    if method in (rc.RAW, rc.CLEAN):
        with direct.direct_only():
            features = blind.mpgcn_direct.streams(**dict(x, anchor=int(x["anchor"])))
        return dict(x, features=features)
    need(method == rc.FULL, "Unknown recognition method")
    root = ev.p4_window(x)
    trace = ofmr_upstream.compute(root)
    z, y, take = p4.recovery_args(root, trace)
    fill = ofmr.recover(z, y, take, "M-B")
    remain = fill["M_remain"]
    f = rmfm.features(
        fill["coordinates"], fill["post_valid"], remain, x["occupied"], root["ball"]
    )
    # 逐层与冻结入口核对。PAD 公开轨迹使用已转换的占位，Xoff 保留原样输入。
    ref = repair_window(x["xy"], observed=x["observed"], occupied=x["occupied"])
    for field in fields(ref.pad):
        if field.name not in {"raw", "parameters"}:
            ev.same(field.name, z[field.name], getattr(ref.pad, field.name))
    ev.check_pad(z)
    equal("PAD", trace["alarm"][ref.pad.frames], ref.pad.alarm)
    equal("accepted", take, ref.offset_accepted)
    equal("SOR", trace["xoff"], ref.after_offsets)
    equal("OFMR", fill["write"], ref.missing_recovered)
    equal("post_valid", fill["post_valid"], ref.post_valid)
    equal("M_remain", remain, ref.M_remain)
    equal("recovered", f["human"], ref.model_coordinates)
    equal("pre", f["pre"], build_features(ref.model_coordinates, root["ball"]))
    equal("RMFM", f["post"], recognition_features(ref, root["ball"]))
    return dict(
        x,
        **{"trace_" + k: v for k, v in trace.items()},
        **{"fill_" + k: v for k, v in fill.items()},
        pre=f["pre"],
        post=f["post"],
        dependencies=dependencies(remain, x["occupied"]),
        features=f["post"].astype(np.float32),
    )


def load(public, sid, digest):
    path = public / (sid + ".npz")
    with restricted(path):
        x = spec.arrays(path, digest)
        need(spec.observable(x) == sid, "Wrong current sample")
    for a in x.values():
        a.setflags(write=False)
    return x


def infer(net, method, batch, plan):
    with (
        restricted(),
        direct.direct_only() if method != rc.FULL else nullcontext(),
        torch.inference_mode(),
    ):
        values = np.stack([d["features"] for d in batch])
        features, logits = blind.forward(net, values, [plan])
        for d, actual, y in zip(batch, features, logits, strict=True):
            equal("network prehook", d["features"], actual)
            d.update(features=actual, logits=y)


def store(out, ident, data):
    path = out / (ident + ".npz")
    with io.output(path):
        return spec.store(path, data)


def run_group(net, method, ids, public, hashes, size, out):
    records_by_id = {}
    calls = []
    with restricted():
        plans = windows.batches(len(ids), size)
    for row in plans:
        start = row["start"]
        chunk = ids[start : start + row["actual"]]
        data = []
        for _, sid in chunk:
            x = load(public, sid, hashes[sid])
            with restricted():
                data.append(build(method, x))
        infer(net, method, data, dict(row, start=0))
        with restricted():
            records = [
                ev.record(method, sid, d)
                for (_, sid), d in zip(chunk, data, strict=True)
            ]
            call = dict(
                method=method,
                keys=[k for k, _ in chunk],
                padding=row["padding"],
                inputs=[r["tensor"] for r in records],
                outputs=fp([r["scores"] for r in records]),
            )
        for (k, _), d, r in zip(chunk, data, records, strict=True):
            records_by_id[k] = dict(r, file=store(out, k, d), call=fp(call))
        calls.append(call)
    return records_by_id, calls


def inherit(doc, previous, digest, public, out, allowed):
    if previous is None:
        need(digest is None, "Unexpected old prediction digest")
        return
    path = previous.absolute()
    need(path.name == "seal.json", "Expected previous seal")
    with restricted(path):
        old = windows.document(path, digest)
    with restricted(*allowed):
        ev.header(old, doc["version"])
        need(
            old["before"] == doc["before"]
            and all(
                old["grant"][k] == doc["grant"][k]
                for k in ("admission_sha256", "generator")
            ),
            "Different admission or input generator",
        )
    ticket = doc["ticket"]
    matched = {
        k
        for k, job in ticket["jobs"].items()
        if fp(job) == fp(old["ticket"]["jobs"].get(k))
    }
    reuse = {ident for k in matched for ident in ev.task_ids(ticket["jobs"][k])}
    for ident in sorted(reuse):
        r = old["cases"][ident]
        sid = r["input"]
        load(public, sid, ticket["windows"][sid])
        source = path.parent / (ident + ".npz")
        with restricted(source):
            data = spec.arrays(source, r["file"])
        with restricted():
            ev.check_case(old, ident, data)
        doc["cases"][ident] = dict(r, file=store(out, ident, data))
        doc["reused"].append(ident)
    if reuse:
        doc["previous"] = digest


@io.session()
def predict(source, *, grant_sha256, previous, previous_sha256, out):
    path = source.absolute()
    need(path.name == "grant.json", "Expected a controlled grant")
    public = path.parent / "public"
    with restricted(path, public / "ticket.json"):
        grant = windows.document(path, grant_sha256)
        ticket = windows.document(public / "ticket.json", grant["ticket_sha256"])
    with restricted(ROOT / direct.PROVENANCE):
        files = blind.implementation() + [ROOT / p for p in UPSTREAM]
    with restricted(*files):
        impl = spec.implementation()
        spec.validate(grant, ticket)
    with restricted():
        expected = ev.tasks(ticket)
        doc = dict(
            grant=grant,
            ticket=ticket,
            version=impl,
            cases={},
            computed=[],
            reused=[],
            batches=[],
            before=ticket["model"],
            after=ticket["model"],
            previous=None,
        )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        inherit(doc, previous, previous_sha256, public, out, files)
        with restricted():
            pending = {k: v for k, v in expected.items() if k not in doc["cases"]}
        if pending:
            with restricted(*files):
                net = blind.initialize()
            with restricted():
                need(blind.state(net) == doc["before"], "Wrong initialized network")
            for method in (rc.CLEAN, rc.RAW, rc.FULL):
                group = [(k, sid) for k, (m, sid) in pending.items() if method == m]
                if group:
                    hashes = {sid: ticket["windows"][sid] for _, sid in group}
                    rows, calls = run_group(
                        net,
                        method,
                        group,
                        public,
                        hashes,
                        impl["network"]["batch_size"],
                        out,
                    )
                    doc["cases"].update(rows)
                    doc["computed"].extend(rows)
                    doc["batches"].extend(calls)
            with restricted():
                doc["after"] = blind.state(net)
                need(
                    all(not m.training for m in net.modules()), "Network left eval mode"
                )
        with restricted(*files):
            ev.header(doc, impl, grant_sha256)
    finally:
        torch.set_num_threads(threads)
    target = out / "seal.json"
    raw = wire(doc)
    with io.output(target):
        with target.open("xb") as f:
            f.write(raw)
    with restricted(target):
        digest = sha(target)
    return dict(
        seal=str(target),
        seal_sha256=digest,
        grant_sha256=grant_sha256,
        pieces=len(ticket["jobs"]),
        members=len(ticket["jobs"]) * len(ticket["members"]),
        unique_inputs=len(expected),
        computed=len(doc["computed"]),
        reused=len(doc["reused"]),
        calls=len(doc["batches"]),
        padding=sum(b["padding"] for b in doc["batches"]),
        formal_eligible=False,
    )
