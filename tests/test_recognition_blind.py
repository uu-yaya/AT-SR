"""P6 V03–04、V12。仅在临时目录构造匿名合成票据。"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import torch

from tests import test_mpgcn_acceptance
from utils.io import read, save, sha
from utils.experiment.predict import recognition_blind as blind
from utils.experiment.scoring import recognition_scores as score


def admission(cli):
    _, a = cli("inputs", "--mpgcn-synthetic")
    _, b = cli("predict", "--mpgcn-series", a["public"], "--scenario", "first50")
    args = ["--series-sha256", b["series_sha256"], "--binding", a["binding"]]
    _, c = cli("score", "--score-mpgcn-series", b["series"], *args)
    args += ["--series", b["series"], "--ledger-sha256", c["ledger_sha256"]]
    review, _ = cli("score", "--review-mpgcn", c["ledger"], *args)
    frozen, model = cli(
        "score",
        "--freeze-mpgcn",
        review,
        "--review-sha256",
        sha(review),
        "--ledger",
        c["ledger"],
        *args,
    )
    _, r = cli(
        "inputs",
        "--recognition-lineage",
        b["series"],
        "--series-sha256",
        b["series_sha256"],
    )
    gate, _ = cli(
        "score",
        "--admit-recognition",
        frozen,
        "--freeze-sha256",
        sha(frozen),
        "--identity-sha256",
        model["identity_sha256"],
        "--lineage",
        r["lineage"],
        "--lineage-sha256",
        r["lineage_sha256"],
        "--series",
        b["series"],
        "--ledger",
        c["ledger"],
        "--binding",
        a["binding"],
        "--review",
        review,
    )
    return [
        gate,
        "--admission-sha256",
        sha(gate),
        "--identity",
        model["identity"],
        "--identity-sha256",
        model["identity_sha256"],
    ]


class Blind(unittest.TestCase):
    root: Path
    runner: test_mpgcn_acceptance.SyntheticAcceptance
    args: list
    samples: dict

    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.runner = test_mpgcn_acceptance.SyntheticAcceptance()
        cls.runner.root = cls.root
        cli = cls.runner.invoke
        cls.args = admission(cli)
        cls.samples = {}
        for variant in ("clean", "base", "labels", "truth"):
            method = "Clean-Ref" if variant == "clean" else "Unrepaired"
            _, prepared = cli(
                "inputs",
                "--prepare-recognition",
                *cls.args,
                "--method",
                method,
                "--variant",
                "base" if variant == "clean" else variant,
            )
            args = [
                "--blind-recognition",
                prepared["grant"],
                "--grant-sha256",
                prepared["grant_sha256"],
            ]
            if variant == "clean":
                # 已加载资源包和 ZIP 编码的进程可能掩盖首次启动时的违规读取。
                result = subprocess.run(
                    [
                        sys.executable,
                        "-IB",
                        Path(sys.executable).with_name("atsr-predict"),
                        *args,
                        "--output-root",
                        cls.root,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                run = read(result.stdout.strip())
            else:
                _, run = cli("predict", *args)
            cls.samples[variant] = (prepared, run)

    def test_same_public_different_truth(self):
        a, r = self.samples["base"]
        for variant in ("labels", "truth"):
            b, s = self.samples[variant]
            self.assertEqual(a["ticket_sha256"], b["ticket_sha256"])
            self.assertNotEqual(a["grant_sha256"], b["grant_sha256"])
            self.assertNotEqual(a["binding_sha256"], b["binding_sha256"])
            self.assertEqual(read(r["seal"])["rows"], read(s["seal"])["rows"])
            column = "label" if variant == "labels" else "artificial"
            for left, right in zip(
                read(a["binding"])["rows"], read(b["binding"])["rows"], strict=True
            ):
                self.assertNotEqual(left.pop(column), right.pop(column))
                self.assertEqual(left, right)
            self.runner.invoke(
                "score",
                "--score-recognition",
                s["seal"],
                "--seal-sha256",
                s["seal_sha256"],
                "--grant-sha256",
                a["grant_sha256"],
                "--binding",
                a["binding"],
                refusal="grant",
            )
            with self.assertRaises(ValueError):
                score.score(
                    Path(r["seal"]),
                    seal_sha256=r["seal_sha256"],
                    grant_sha256=a["grant_sha256"],
                    binding=Path(b["binding"]),
                    out=self.root,
                )

    def test_direct_actual_input_and_offline(self):
        for a, r in self.samples.values():
            seal = read(r["seal"])
            self.assertEqual(seal["before"], seal["after"])
            self.assertEqual([x["actual"] for x in seal["batches"]], [16, 5])
            self.assertEqual(len(seal["rows"]), 21)
            with np.load(Path(r["seal"]).with_name("forward.npz")) as f:
                self.assertEqual(f["features"].shape, (21, 4, 4, 20, 216, 1))
                self.assertEqual(f["features"].dtype, np.float32)
                self.assertEqual(f["logits"].shape, (21, 8))
            with (
                patch.object(blind.direct, "initialize", side_effect=AssertionError),
                patch.object(blind.mpgcn_direct, "streams", side_effect=AssertionError),
            ):
                _, res = self.runner.invoke(
                    "score",
                    "--score-recognition",
                    r["seal"],
                    "--seal-sha256",
                    r["seal_sha256"],
                    "--grant-sha256",
                    a["grant_sha256"],
                    "--binding",
                    a["binding"],
                )
                self.assertEqual(res["members"], 21)
                self.assertEqual(res["forward_calls"], 0)

    def test_fail_before_truth(self):
        a, r = self.samples["base"]
        path = Path(r["seal"])
        original = path.read_bytes()
        with patch.object(score, "join", side_effect=AssertionError):
            try:
                for change in (
                    "member",
                    "scores",
                    "prediction",
                    "extra",
                    "drop",
                    "swap",
                    "after",
                ):
                    doc = read(path)
                    rows = doc["rows"]
                    if change == "drop":
                        rows.pop()
                    if change == "swap":
                        rows[0], rows[1] = rows[1], rows[0]
                    if change == "member":
                        rows[-1]["member"] = rows[0]["member"]
                    if change == "scores":
                        rows[3]["scores"][1] += 0.01
                    if change == "prediction":
                        rows[-1]["prediction"] = True
                    if change == "extra":
                        doc["labels"] = 1
                    if change == "after":
                        doc["after"] = {}
                    save(path, doc)
                    with self.assertRaises(ValueError, msg=change):
                        score.score(
                            path,
                            seal_sha256=sha(path),
                            grant_sha256=a["grant_sha256"],
                            binding=Path(a["binding"]),
                            out=self.root,
                        )
                    path.write_bytes(original)
            finally:
                path.write_bytes(original)

    def test_private_reads_blocked(self):
        a, _ = self.samples["base"]
        clean = self.samples["clean"][1]["seal"]
        private = self.root / "training-private.json"
        save(private, dict(synthetic=True))
        for target in (a["binding"], clean, self.args[0], private):

            def inject(**values):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    try:
                        pool.submit(Path(target).read_bytes).result()
                    except PermissionError:
                        pass
                return np.zeros((4, 4, 20, 216, 1), np.float32)

            with patch.object(blind.mpgcn_direct, "streams", side_effect=inject):
                with self.assertRaises(PermissionError):
                    blind.predict(
                        Path(a["grant"]), grant_sha256=a["grant_sha256"], out=self.root
                    )
        self.assertTrue(read(a["binding"]))

    def test_bad_public(self):
        a, _ = self.samples["clean"]
        ticket = Path(a["ticket"])
        original = ticket.read_bytes()
        try:
            save(ticket, {**read(ticket), "label": 4})
            with self.assertRaises(ValueError):
                blind.predict(
                    Path(a["grant"]), grant_sha256=a["grant_sha256"], out=self.root
                )
        finally:
            ticket.write_bytes(original)

    def test_no_private_access_during_setup_or_batching(self):
        a, _ = self.samples["base"]

        def injected(*args, **kw):
            try:
                Path(a["binding"]).read_bytes()
            except PermissionError:
                pass
            raise AssertionError("private read permitted or violation suppressed")

        for owner, name in (
            (blind, "implementation"),
            (blind, "initialize"),
            (blind.spec, "batches"),
            (blind, "forward"),
        ):
            with (
                self.subTest(name=name),
                patch.object(owner, name, side_effect=injected),
            ):
                with self.assertRaises(PermissionError):
                    blind.predict(
                        Path(a["grant"]), grant_sha256=a["grant_sha256"], out=self.root
                    )
                self.assertFalse((self.root / "seal.json").exists())

    def test_wrong_ball_and_same_count_swap(self):
        a, _ = self.samples["clean"]
        src = Path(a["ticket"])
        grant = read(a["grant"])
        raw = src.with_name("windows.npz").read_bytes()
        for kind in ("reorder", "ball", "private", "wrong-mode", "relabel-grant"):
            with self.subTest(kind=kind):
                ticket = read(src)
                data = raw
                if kind == "ball":
                    obs = blind.spec.unpack(raw, blind.spec.FIELDS)
                    obs["ball"][[0, 16]] = obs["ball"][[16, 0]]
                    buf = BytesIO()
                    np.savez_compressed(buf, **obs)
                    data = buf.getvalue()
                    ticket["windows_sha256"] = sha256(data).hexdigest()
                if kind == "reorder":
                    ticket["members"][0], ticket["members"][16] = (
                        ticket["members"][16],
                        ticket["members"][0],
                    )
                if kind == "private":
                    ticket["members"][0]["seed"] = 0
                if kind == "wrong-mode":
                    ticket["protocol"]["formal_eligible"] = 0
                new = dict(
                    grant, ticket_sha256=sha256(blind.spec.wire(ticket)).hexdigest()
                )
                if kind == "relabel-grant":
                    new["label"] = 0
                with self.assertRaises(ValueError):
                    blind.spec.check_grant(new, ticket, data)

    def test_forward_artifact_rebound_or_padded(self):
        a, r = self.samples["base"]
        original = Path(r["seal"])
        d = self.root / "rebound"
        d.mkdir()
        (d / "windows.npz").write_bytes(original.with_name("windows.npz").read_bytes())
        for change in ("feature", "padding", "logits", "tail"):
            with (
                self.subTest(case=change),
                patch.object(score, "join", side_effect=AssertionError),
            ):
                doc = read(original)
                with np.load(original.with_name("forward.npz")) as file:
                    x, y = file["features"], file["logits"]
                if change == "feature":
                    x[-1, 0, 0, 0, 17, 0] += 1
                    doc["rows"][-1]["tensor"] = blind.content(x[-1])
                if change == "padding":
                    x, y = np.concatenate((x, x[-1:])), np.concatenate((y, y[-1:]))
                if change == "logits":
                    y[-1, -1] = np.nan
                if change == "tail":
                    doc["batches"][-1]["actual"] = 16
                np.savez_compressed(d / "forward.npz", features=x, logits=y)
                doc["forward_sha256"] = sha(d / "forward.npz")
                path = d / "seal.json"
                save(path, doc)
                with self.assertRaises(ValueError):
                    score.score(
                        path,
                        seal_sha256=sha(path),
                        grant_sha256=a["grant_sha256"],
                        binding=Path(a["binding"]),
                        out=d,
                    )
                self.assertFalse((d / "scored.json").exists())


class Scores(unittest.TestCase):
    def test_margins(self):
        for x in (2.1, 2.6):
            value = score.assess([3.0, x, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1)
            self.assertEqual((value["correct"], value["competitor"]), (False, 0))
            self.assertAlmostEqual(value["margin"], x - 3.0)
        value = score.assess([3.0, 3.0] + [1.0] * 6, 0)
        self.assertEqual(
            (value["correct"], value["competitor"], value["margin"]), (True, 1, 0)
        )


class BatchBoundary(unittest.TestCase):
    def test_temporary_drift(self):
        class Net(torch.nn.Module):
            b: torch.Tensor

            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(1), requires_grad=False)
                self.register_buffer("b", torch.ones(1))

            def forward(self, x):
                return (self.p + self.b).expand(len(x), 8), None

        for field in ("p", "b"):
            for when in ("between", "within", "during", "grad", "mode"):
                with self.subTest(field=field, when=when):
                    net = Net().eval()
                    tensor = getattr(net, field)
                    edits: list[str] = []

                    def pre(module, args):
                        if when == "during":
                            tensor.add_(1)

                    def post(module, args, result):
                        if when == "grad":
                            tensor.requires_grad_(True)
                        elif when == "mode":
                            module.train()
                        elif when == "within":
                            tensor.add_(1)
                            tensor.sub_(1)
                        elif when == "during":
                            tensor.sub_(1)
                        else:
                            tensor.add_(-1 if edits else 1)
                        edits.append(when)

                    net.register_forward_pre_hook(pre)
                    net.register_forward_hook(post)
                    values = np.zeros((3, 2), dtype=np.float32)
                    with torch.inference_mode(), self.assertRaises(ValueError):
                        blind.forward(net, values, blind.spec.batches(3, 2))

    def test_debug_and_workers(self):
        for event in (
            "sys.settrace",
            "sys._current_frames",
            "subprocess.Popen",
            "os.listdir",
        ):
            with (
                self.subTest(event=event),
                self.assertRaises(PermissionError),
                blind.restricted(),
            ):
                with self.assertRaises(PermissionError):
                    sys.audit(event)
