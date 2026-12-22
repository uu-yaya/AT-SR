"""V09–10 的封存格式。仅处理合成票据，不接收外部模型或数据集。"""

import re
import torch
from utils.io import need
from utils.readers.volleyball_roster import CLASSES
from .inputs.build import fingerprint
from .inputs.manifests import content
from .mpgcn_contract import contract
from .mpgcn_validation import ticket
from .mpgcn_verify import config, version
from .pad_contract import checked_json, key


class Probe(torch.nn.Module):
    """固定合成映射。阈值和类别轮换只用于生成可重载的验收样例。"""

    def __init__(self, scenario, epoch):
        super().__init__()
        peaks = (50,) if scenario == "first50" else (32, 47)
        boundary = 737 if epoch in peaks else 738 + epoch % 32
        self.boundary = torch.nn.Parameter(
            torch.tensor(
                [float(boundary if scenario != "zero" else 0)], dtype=torch.float32
            ),
            requires_grad=False,
        )
        self.register_buffer(
            "shift",
            torch.tensor([1.0 if scenario != "zero" else 2.0], dtype=torch.float32),
        )

    def forward(self, values):
        base = values[:, :8].argmax(1)
        change = (values[:, -1] >= self.boundary) * self.shift
        predicted = (base + change.long()) % 8
        return torch.nn.functional.one_hot(predicted, 8).float()


def header(run, scenario):
    cfg = config()
    need(
        isinstance(run, str)
        and re.fullmatch("[a-f0-9]{32}", run)
        and scenario in ("tie", "zero", "first50"),
        "Unexpected synthetic run or scenario",
    )
    size = cfg["dataset_args"]["eval_batch_size"]
    data = ticket()
    n = len(data["members"])
    return dict(
        schema="atsr.verify.synthetic.series.v2",
        contract=contract(),
        mode="Verify",
        run=run,
        scenario=scenario,
        split="synthetic/validation",
        classes=list(CLASSES),
        model="synthetic-probe",
        dtype="float32",
        public_id=fingerprint(data),
        epochs=cfg["scheduler_args"][cfg["lr_scheduler"]]["max_epoch"],
        sizes=[min(size, n - start) for start in range(0, n, size)],
        version=version(
            "utils/experiment/mpgcn_series.py",
            "utils/experiment/mpgcn_validation.py",
            "utils/experiment/predict/mpgcn_series.py",
            "utils/experiment/predict/mpgcn_validation.py",
            "utils/experiment/predict/handoff.py",
            "utils/readers/volleyball_roster.py",
        ),
    )


def checkpoint(net, head, epoch):
    def store(items):
        return {
            k: dict(
                **content(v.detach().cpu().numpy()), values=v.detach().cpu().tolist()
            )
            for k, v in items
        }

    return dict(
        header_id=fingerprint(head),
        run=head["run"],
        epoch=epoch,
        parameters=store(net.named_parameters()),
        buffers=store(net.named_buffers()),
    )


def restore(snapshot, head, epoch):
    expected = checkpoint(Probe(head["scenario"], epoch), head, epoch)
    need(
        fingerprint(snapshot) == fingerprint(expected),
        f"Epoch {epoch}: checkpoint or run differs",
    )
    net = Probe("zero", 1)
    tensors = {
        k: torch.tensor(d["values"], dtype=torch.float32)
        for part in ("parameters", "buffers")
        for k, d in snapshot[part].items()
    }
    net.load_state_dict(tensors, strict=True)
    need(
        checkpoint(net, head, epoch) == expected,
        f"Epoch {epoch}: strict reload mismatch",
    )
    return net.eval()


def metadata(head, epoch, state_digest):
    return dict(
        header_id=fingerprint(head),
        run=head["run"],
        epoch=epoch,
        mode="Verify",
        model_sha256=state_digest,
        classes=head["classes"],
        public_id=head["public_id"],
        sizes=head["sizes"],
    )


def manifest(source, digest):
    need(source.name == "series.json", "Expected registered series")
    data = checked_json(source.absolute(), digest)
    need(set(data) == {"header", "rounds"}, "Unexpected series fields")
    h = data["header"]
    expected = header(h["run"], h["scenario"])
    if h.get("schema") == "atsr.verify.synthetic.series.v1":
        # #93 的原始登记只用于旧版复评分和重放。所有其他依赖仍与当前版本逐项相符。
        need(h["scenario"] in ("tie", "zero"), "Unsupported legacy scenario")
        expected.pop("contract")
        expected["schema"] = h["schema"]
        expected["version"]["files"]["utils/experiment/mpgcn_series.py"] = (
            "13b4f3f1f133f552ca82be5dcca6c69d956bf798828eaea00f2aa122515a889f"
        )
        need(
            fingerprint(expected["version"])
            == "0986792d2e437cadf2e5f8b69519c9fda4e729a906fed8f1c53b6288394fe293",
            "Unrecognized original #93 version",
        )
    need(
        fingerprint(h) == fingerprint(expected),
        "Series configuration or source differs",
    )
    rounds = data["rounds"]
    for i in range(1, h["epochs"] + 1):
        need(len(rounds) >= i, f"Missing epoch {i}")
        row = rounds[i - 1]
        need(
            set(row) == {"epoch", "state", "prediction"}
            and type(row["epoch"]) is int
            and row["epoch"] == i,
            f"Missing or misplaced epoch {i}",
        )
        key(row["state"])
        key(row["prediction"])
    need(len(rounds) == h["epochs"], "Additional epoch")
    return h, rounds


def fetch(folder, head, row):
    epoch = row["epoch"]
    model = checked_json(folder / f"state-{epoch:02d}.json", row["state"])
    expected = checkpoint(Probe(head["scenario"], epoch), head, epoch)
    need(
        fingerprint(model) == fingerprint(expected),
        f"Epoch {epoch}: unregistered checkpoint",
    )
    data = checked_json(folder / f"round-{epoch:02d}.json", row["prediction"])
    need(
        set(data) == {"meta", "rows", "padded_tail"}
        and fingerprint(data["meta"])
        == fingerprint(metadata(head, epoch, row["state"])),
        f"Epoch {epoch}: wrong seal",
    )
    return model, data
