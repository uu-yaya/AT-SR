"""只接收匿名 float32 窗口或标明为符号的输入。替身不接收方法、条件、标签或评价参照。"""

from hashlib import sha256
from uuid import uuid4

import numpy as np

from utils.io import need
from .preflight import digest
from .preflight_feature_numpy import SHAPE
from .preflight_selection import verify_identity
from .inputs.manifests import content


def tensor_id(x):
    need(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.shape == SHAPE
        and np.isfinite(x).all(),
        "Bad actual float32 feature input",
    )
    return digest(content(x))


def symbol_ids(members, input_id, method, n):
    # 未做几何验证的成员只用独立符号，不能把第一个窗口的数值复制到其余成员。
    prefix = digest(["symbolic-only", input_id, method]).encode()
    return [sha256(prefix + member.encode()).hexdigest() for member in members[n:]]


class RecognitionStub:
    """显式注入 F09 获选符号参数及缓冲，记录调用次数与两种输入的实际消费量。"""

    __slots__ = ("model", "buffers", "state_sha256", "calls", "actual", "symbolic")

    def __init__(self, identity):
        self.model = identity["model"]
        self.buffers = identity["buffers"]
        self.state_sha256 = identity["state_sha256"]
        self.calls = self.actual = self.symbolic = 0

    def receive(self, batch):
        ids = []
        for x in batch:
            if type(x) is str:
                self.symbolic += 1
                ids.append(x)
            else:
                self.actual += 1
                ids.append(tensor_id(x))
        self.calls += 1
        # 每个输入的八个确定性替身分量。相同状态和实参一定同分，不使用方法名称。
        values = np.frombuffer(bytes.fromhex("".join(ids)), dtype="<u4").reshape(-1, 8)
        salt = np.frombuffer(
            bytes.fromhex(digest([self.model, self.buffers])), dtype="<u4"
        )
        return ids, ((values ^ salt) & 0xFFFFFF).astype(np.float32)


def check_stub(stub, identity, *, fresh=False):
    need(
        type(stub) is RecognitionStub
        and all(
            getattr(stub, k) == identity[k]
            for k in ("model", "buffers", "state_sha256")
        ),
        "Execution object differs from selected parameters or buffers",
    )
    need(
        not fresh or (stub.calls, stub.actual, stub.symbolic) == (0, 0, 0),
        "Expected unused isolated stub",
    )


def run_piece(stub, identity, cases, symbols):
    actual = [item["features"] for item in cases]
    expected = [tensor_id(x) for x in actual] + symbols
    batches = [x.copy() for x in actual] + symbols
    outputs = []
    for i in range(0, len(batches), 16):
        batch = batches[i : i + 16]
        check_stub(stub, identity)
        ids, values = stub.receive(batch)
        check_stub(stub, identity)
        need(
            ids == expected[i : i + 16]
            and values.shape == (len(batch), 8)
            and values.dtype == np.float32
            and np.isfinite(values).all(),
            "Wrong received inputs or scores",
        )
        outputs.append(values)
    return expected, np.concatenate(outputs)


def cold_pair(left, right, identity, pin, *, run_id, stub):
    """单独冷重放一对微差输入。两份回执的首签摘要须独立保管。"""
    verified = verify_identity(identity, pin, run_id=run_id)
    check_stub(stub, verified, fresh=True)
    expected = [tensor_id(x) for x in (left, right)]
    ids, scores = stub.receive([left.copy(), right.copy()])
    check_stub(stub, verified)
    need(stub.calls == 1 and stub.actual == 2 and ids == expected, "Wrong replay input")
    receipt = dict(
        execution=uuid4().hex,
        model=pin,
        inputs=ids,
        outputs=content(scores),
        mode="synthetic-Verify",
        formal_eligible=False,
    )
    return receipt, digest(receipt)


def review_flip(left, right, scores, identity_pin, *, replay=None):
    """只读核对相同实参与容差内非零差异。相同输入即使重放也不能改判。"""
    expected = [tensor_id(x) for x in (left, right)]
    need(
        scores.dtype == np.float32
        and scores.shape == (2, 8)
        and np.isfinite(scores).all(),
        "Invalid pair scores",
    )
    different = np.abs(left.astype(float) - right.astype(float))
    if not np.any(different):
        need(
            np.array_equal(scores[0], scores[1]), "Different scores for identical input"
        )
        return False
    if np.any(different > 1e-6) or scores[0].argmax() == scores[1].argmax():
        return False
    need(
        type(replay) in (tuple, list) and len(replay) == 2,
        "Independent cold replay required for sub-tolerance flip",
    )
    runs = set()
    for item in replay:
        need(
            type(item) in (tuple, list) and len(item) == 2 and type(item[0]) is dict,
            "Wrong replay receipt",
        )
        row, pin = item
        run = row.get("execution")
        need(
            type(run) is str
            and len(run) == 32
            and run not in runs
            and digest(row) == pin
            and row
            == dict(
                execution=run,
                model=identity_pin,
                inputs=expected,
                outputs=content(scores),
                mode="synthetic-Verify",
                formal_eligible=False,
            ),
            "Mismatched or reused cold replay",
        )
        runs.add(run)
    return True
