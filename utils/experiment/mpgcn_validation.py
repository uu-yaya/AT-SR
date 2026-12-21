"""V08 合成账本的公开协议。两个固定线性探针仅用于核对整数计数。"""

import numpy as np
from utils.io import need
from utils.readers.volleyball_roster import CLASSES
from utils.readers.volleyball_inventory import EXPECTED
from .inputs.build import fingerprint
from .inputs.manifests import content
from .mpgcn_verify import config, version

FORMAT = "atsr.verify.synthetic.validation.v1"


def ticket():
    n = EXPECTED["validation"][1]
    x = np.zeros((n, 9), dtype=np.float32)
    idx = np.arange(n)
    x[idx, idx % 8] = 1
    x[0, 1] = 1
    x[[696, 697, 768], 8] = 1
    return dict(
        schema=FORMAT,
        members=[f"synthetic/validation/{i:04d}" for i in idx],
        inputs=x.tolist(),
    )


def weights(model):
    need(model in ("A", "B"), "Synthetic probes A and B only")
    w = np.eye(8, 9, dtype=np.float32)
    if model == "B":
        w[7, 8] = 2
    return w


def metadata(model, epoch):
    cfg = config()
    n = EXPECTED["validation"][1]
    size = cfg["dataset_args"]["eval_batch_size"]
    need(
        type(epoch) is int
        and 1 <= epoch <= cfg["scheduler_args"][cfg["lr_scheduler"]]["max_epoch"],
        "Invalid epoch",
    )
    return dict(
        schema=FORMAT,
        mode="Verify",
        model=model,
        model_sha256=fingerprint({"weight": content(weights(model))}),
        epoch=epoch,
        classes=list(CLASSES),
        public_id=fingerprint(ticket()),
        dtype="float32",
        device="cpu",
        sizes=[min(n - i, size) for i in range(0, n, size)],
        atol=0,
        rtol=0,
        version=version(
            "utils/experiment/mpgcn_validation.py",
            "utils/experiment/predict/mpgcn_validation.py",
            "utils/experiment/predict/handoff.py",
            "utils/readers/volleyball_roster.py",
        ),
    )
