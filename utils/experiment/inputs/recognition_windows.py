"""准备合成直识别窗口。标签和人工缺失来源只进入单独的受控绑定。"""

from uuid import uuid4
import numpy as np

from utils.io import need, save, sha
from .build import fingerprint
from .. import recognition_contract as rc
from .. import recognition_windows as spec
from ..mpgcn_verify import version
from ..pad_contract import key
from ..predict import mpgcn_direct as direct
from ..predict.recognition_model import open_probe


def admission(source, admission_sha256, identity, identity_sha256):
    receipt = spec.document(source, admission_sha256)
    need(
        receipt["entry"] == "--admit-recognition"
        and receipt["mode"] == "Verify"
        and receipt["schema"] == "atsr.mpgcn.verify.v1"
        and receipt["scope"] == "synthetic"
        and receipt["formal"] is False
        and receipt["formal_eligible"] is False
        and receipt["training_executed"] is False
        and receipt["ok"] is True
        and receipt["identity_sha256"] == key(identity_sha256)
        and receipt["version"]
        == version(
            "utils/experiment/scoring/recognition_admission.py",
            "utils/experiment/predict/recognition_model.py",
        ),
        "Invalid synthetic admission",
    )
    # 仅复查合成来源。十维 Probe 不参与四路识别。
    _, info = open_probe(identity, identity_sha256)
    need(
        fingerprint(
            [
                receipt[k]
                for k in ("run", "epoch", "model_sha256", "approval", "contract")
            ]
        )
        == fingerprint(
            [info[k] for k in ("run", "epoch", "model_sha256", "approval", "contract")]
        ),
        "Admission and identity differ",
    )
    counts = receipt["correct_by_epoch"]
    need(
        len(counts) == 65
        and all(type(v) is int and 0 <= v <= 773 for v in counts)
        and counts.index(max(counts)) + 1 == info["epoch"]
        and receipt["checked_entries"] == 65 * 773,
        "Invalid admission coverage",
    )


def example(i, anchor, method, variant):
    x = direct.fixture()
    x["frames"] += anchor - x["anchor"]
    x["ball_frames"] += anchor - x["anchor"]
    x["anchor"] = anchor
    x["xy"][10, 7, 10, 0] += 137 * i
    x["ball"] = x["ball"].astype(np.float64)
    x["ball"][18, 0] += i
    artificial = []
    sites = ((4, 0, 8), (15, 6, 12))
    point = sites[int(variant == "truth")]
    native = sites[1 - int(variant == "truth")]
    x["observed"][native] = False
    x["xy"][native] = 0
    if method == rc.RAW:
        # 两个显式缺失位置中一个为人工缺失，另一个按原生缺口处理。
        # 更换评价来源不会改变当前观测。该夹具不执行正式扰动抽样。
        artificial = [dict(point=list(point), original=x["xy"][point].tolist())]
        x["observed"][point] = False
        x["xy"][point] = 0
    return x, artificial


def prepare(
    source, *, admission_sha256, identity, identity_sha256, method, variant="base", out
):
    from ..predict.recognition_blind import initialize, state

    need(
        method in (rc.CLEAN, rc.RAW)
        and variant in ("base", "labels", "truth")
        and (variant != "truth" or method == rc.RAW),
        "Invalid synthetic method or private variant",
    )
    admission(source, admission_sha256, identity, identity_sha256)
    protocol = spec.protocol(method)
    samples = []
    truth = []
    for i, member in enumerate(spec.members()):
        x, artificial = example(i, member[2], method, variant)
        samples.append(x)
        truth.append(
            dict(
                member=fingerprint(member),
                key=member,
                label=(i + int(variant == "labels")) % len(rc.CLASSES),
                artificial=artificial,
            )
        )
    out.chmod(0o700)
    public = out / "public"
    public.mkdir()
    path = public / "windows.npz"
    np.savez_compressed(
        path, **{k: np.stack([s[k] for s in samples]) for k in sorted(spec.FIELDS)}
    )
    ticket = public / "ticket.json"
    model = state(initialize())
    save(
        ticket,
        dict(
            protocol=protocol,
            members=spec.descriptors(spec.windows(path.read_bytes())),
            windows_sha256=sha(path),
            model=model,
        ),
    )
    binding = out / "binding.json"
    save(
        binding,
        dict(
            schema=spec.SCOPE,
            nonce=uuid4().hex,
            ticket_sha256=sha(ticket),
            method=method,
            rows=truth[::-1],
        ),
    )
    grant = out / "grant.json"
    save(
        grant,
        dict(
            schema=spec.SCOPE,
            ticket_sha256=sha(ticket),
            binding_sha256=sha(binding),
            admission_sha256=admission_sha256,
            preparation_sha256=spec.preparation_version(),
        ),
    )
    return dict(
        ticket=str(ticket),
        ticket_sha256=sha(ticket),
        binding=str(binding),
        binding_sha256=sha(binding),
        grant=str(grant),
        grant_sha256=sha(grant),
        members=len(samples),
        method=method,
        formal_eligible=False,
    )
