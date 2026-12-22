"""复用表 59(a) 模板与稀疏登记。未请求原始预测时不向盲端提供参照。"""

from uuid import uuid4

from utils.io import need, save, sha
from .. import (
    recognition_comparison as cc,
    recognition_table as spec,
    recognition_contract as rc,
)
from ..mpgcn_verify import version
from ..inputs.build import fingerprint as fp
from ..predict import recognition_blind as blind
from ..scoring.recognition_pairing import audit
from . import recognition_cases as cases, recognition_c14
from .recognition_windows import admission


def generator():
    return fp(
        [
            cases.generator(),
            version(
                "utils/experiment/inputs/recognition_comparison.py",
                "utils/experiment/inputs/recognition_c14.py",
                "utils/experiment/inputs/whole_window.py",
            ),
        ]
    )


def prepare(
    source, *, admission_sha256, identity, identity_sha256, request, variant, out
):
    admission(source, admission_sha256, identity, identity_sha256)
    need(variant in ("base", "labels"), "Unknown binding")
    plan = cc.pieces(request)
    samples, base = cases.generate(cc.conditions(plan))
    proof = audit(samples, base)
    out.chmod(0o700)
    public = out / "public"
    public.mkdir()
    extra = (
        recognition_c14.generate(samples, base)
        if {"109", "110"}.intersection(request)
        else {}
    )
    if extra:
        recognition_c14.audit(samples, base, extra)
    jobs = cc.jobs(plan, base["windows"] | extra.get("windows", {}))
    window_ids = {sid for job in jobs.values() for sid in job["inputs"]}
    refs = {
        sid: spec.store(out / (sid + ".npz"), samples[sid])
        for sid in samples.keys() - window_ids
    }
    hashes = {
        sid: spec.store(public / (sid + ".npz"), samples[sid])
        for sid in sorted(window_ids)
    }
    ticket = dict(
        schema=cc.SCHEMA,
        mode="synthetic-Verify",
        **spec.schedule(),
        model=blind.state(blind.initialize()),
        jobs=jobs,
        windows=hashes,
    )
    path = public / "ticket.json"
    save(path, ticket)
    members = [
        dict(
            token=t,
            key=m,
            label=(i * 5 + i // 11 + int(variant == "labels")) % len(rc.CLASSES),
        )
        for i, (t, m) in enumerate(zip(rc.tokens(), rc.roster(), strict=True))
    ]
    private = out / "binding.json"
    save(
        private,
        dict(
            base=base,
            c14=extra,
            proof=fp(proof),
            members=members[::-1],
            refs=refs,
            nonce=uuid4().hex,
            request=sorted(set(request)),
            ticket_sha256=sha(path),
        ),
    )
    grant = dict(
        schema=cc.SCHEMA,
        admission_sha256=admission_sha256,
        ticket_sha256=sha(path),
        binding_sha256=sha(private),
        generator=generator(),
        base_generator=cases.generator(),
    )
    cc.validate(grant, ticket)
    dest = out / "grant.json"
    save(dest, grant)
    return dict(
        grant=str(dest),
        grant_sha256=sha(dest),
        ticket=str(path),
        binding=str(private),
        binding_sha256=sha(private),
        pieces=len(plan),
        members=len(plan) * len(members),
        formal_eligible=False,
    )
