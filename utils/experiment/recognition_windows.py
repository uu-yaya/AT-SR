"""P6 合成直识别的可观测接口和离线验封约定。"""

from hashlib import sha256
from io import BytesIO
import json
import platform
import numpy as np
import torch

from utils.io import need
from . import mpgcn_contract
from . import recognition_contract as rc
from .inputs.build import fingerprint
from .inputs.manifests import content
from .mpgcn_verify import config, version
from .pad_contract import checked_bytes, key
from .predict.mpgcn_frozen import wire

SCOPE = "atsr.synthetic.recognition.windows.v1"
FIELDS = {
    "xy",
    "observed",
    "occupied",
    "persons",
    "joints",
    "frames",
    "anchor",
    "ball_frames",
    "ball",
}


def members():
    # 两个视频的标注帧重叠，防止仅靠帧号关联。末批保留五个真实成员。
    size = config()["dataset_args"]["eval_batch_size"]
    roster = rc.roster()
    second = next(i for i, m in enumerate(roster) if m[1] != roster[0][1])
    return roster[:size] + roster[second : second + 5]


def protocol(method):
    need(method in (rc.CLEAN, rc.RAW), "Only direct Verify methods are available")
    return dict(
        schema=SCOPE,
        mode="Verify",
        formal_eligible=False,
        method=method,
        scope="synthetic-direct",
        network="author-mpgcn-initialized-untrained",
        contract=mpgcn_contract.contract(),
        batch_size=config()["dataset_args"]["eval_batch_size"],
        backend=dict(
            device="cpu",
            dtype="float32",
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            threads=1,
        ),
        input_version=version(
            "utils/experiment/recognition_windows.py",
            "utils/experiment/recognition_contract.py",
            "config/volleyball/recognition-verify.yaml",
        ),
    )


def preparation_version():
    # 预测进程不读取生成夹具和分配标签的受控端代码。
    return fingerprint(version("utils/experiment/inputs/recognition_windows.py"))


def predictor_version():
    return version(
        "utils/experiment/predict/recognition_blind.py",
        "utils/experiment/predict/recognition_guard.py",
        "utils/experiment/predict/mpgcn_frozen.py",
        "utils/experiment/predict/mpgcn_direct.py",
    )


def document(path, digest):
    data = checked_bytes(path.absolute(), digest)
    obj = json.loads(data)
    need(
        type(obj) is dict and data == wire(obj),
        "Invalid registration format or duplicate key",
    )
    return obj


def unpack(data, fields):
    with np.load(BytesIO(data), allow_pickle=False) as values:
        need(
            len(values.files) == len(fields) and set(values.files) == fields,
            "Unexpected array fields",
        )
        return dict(values)


def windows(data):
    arrays = unpack(data, FIELDS)
    keys = members()
    need(
        all(x.ndim > 0 and len(x) == len(keys) for x in arrays.values()), "Window count"
    )
    result = []
    for i, (_, _, anchor) in enumerate(keys):
        row = {k: v[i] for k, v in arrays.items()}
        need(
            type(row["anchor"]) is np.int64
            and row["anchor"] == anchor
            and np.array_equal(row["frames"], np.arange(anchor - 10, anchor + 10))
            and np.array_equal(row["ball_frames"], np.arange(anchor - 20, anchor + 21))
            and np.array_equal(row["persons"], np.arange(12))
            and np.array_equal(row["joints"], np.arange(17))
            and all(
                row[k].dtype == np.int64
                for k in ("persons", "joints", "frames", "ball_frames")
            ),
            f"Frame, slot or joint order at {i}",
        )
        observed = row["observed"]
        need(
            row["xy"].shape == (20, 12, 17, 2)
            and row["xy"].dtype == np.float64
            and row["ball"].shape == (41, 2)
            and row["ball"].dtype == np.float64
            and np.isfinite(row["xy"]).all()
            and np.isfinite(row["ball"]).all()
            and observed.shape == (20, 12, 17)
            and observed.dtype == bool
            and row["occupied"].dtype == bool
            and np.array_equal(row["occupied"], observed.any((0, 2)))
            and not (observed & (row["xy"] == 0).all(-1)).any(),
            f"Invalid observation or ball at {i}",
        )
        # 独立核对合成原球的全部 41 帧，含未入网部分和缺球零占位。
        timeline = row["ball_frames"] - anchor + 100
        ball = np.column_stack((timeline, timeline * 3))
        ball[22] = 0
        ball[18, 0] += i
        need(np.array_equal(row["ball"], ball), f"Unexpected synthetic ball at {i}")
        result.append(row)
    return result


def descriptors(batch, order=None):
    return [
        dict(
            member=fingerprint(m),
            observable=fingerprint({k: content(v) for k, v in row.items()}),
            ball=fingerprint(content(row["ball"])),
            frames=fingerprint(content(row["frames"])),
        )
        for m, row in zip(members() if order is None else order, batch, strict=True)
    ]


def check_grant(grant, ticket, data):
    need(
        set(grant)
        == {
            "schema",
            "ticket_sha256",
            "binding_sha256",
            "admission_sha256",
            "preparation_sha256",
        }
        and grant["schema"] == SCOPE
        and key(grant["ticket_sha256"]) == sha256(wire(ticket)).hexdigest(),
        "Invalid grant or ticket",
    )
    key(grant["binding_sha256"])
    key(grant["admission_sha256"])
    key(grant["preparation_sha256"])
    need(
        set(ticket) == {"protocol", "members", "windows_sha256", "model"}
        and ticket["windows_sha256"] == sha256(data).hexdigest(),
        "Input digest or public fields changed",
    )
    expected = protocol(ticket["protocol"]["method"])
    need(
        fingerprint(expected) == fingerprint(ticket["protocol"]),
        "Method, classes, network or version",
    )
    model = ticket["model"]
    need(
        set(model) == {"parameters", "buffers"} and all(key(v) for v in model.values()),
        "Model fields",
    )
    batch = windows(data)
    need(
        fingerprint(ticket["members"]) == fingerprint(descriptors(batch)),
        "Member, input, frame or ball identity/order",
    )
    return batch


def batches(n, size):
    return [
        dict(start=i, actual=min(n - i, size), size=size, padding=max(0, i + size - n))
        for i in range(0, n, size)
    ]


def records(ticket, features, logits):
    n = len(ticket["members"])
    need(
        features.dtype == np.float32
        and features.shape == (n, *ticket["protocol"]["contract"]["shape"])
        and logits.dtype == np.float32
        and logits.shape == (n, len(rc.CLASSES))
        and np.isfinite(features).all()
        and np.isfinite(logits).all(),
        "Nonfinite or invalid forward evidence",
    )
    return [
        dict(**m, tensor=content(x), scores=s.tolist(), prediction=int(s.argmax()))
        for m, x, s in zip(ticket["members"], features, logits, strict=True)
    ]
