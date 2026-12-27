"""在临时目录中检查 WS-41 云端监控及训练、预测两次回传。"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

PROCESS = (
    Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/cloud/process.py"
)
CORE = "a" * 64


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CloudProcess(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = self.root / "app"
        self.runs = self.app / "runs"
        self.trained = self.runs / "train/trained.json"
        self.trained.parent.mkdir(parents=True)
        self.trained.write_text("{}")
        self.audit = {
            "test_labels_opened": False,
            "training": {"epochs": 65, "trained_sha256": digest(self.trained)},
        }
        (self.runs / "train-audit.json").write_text(json.dumps(self.audit))

    def cli(self, *argv, code=0):
        # 子进程只运行临时目录中的合成模块，隔离宿主的 PYTHONPATH、GPU 工具及用户包。
        result = subprocess.run(
            [sys.executable, "-B", PROCESS, *argv],
            cwd=self.app,
            env={"PATH": "", "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stderr if code else result.stdout.strip()

    def add_predictions(self):
        seal = self.runs / "predict/seal.json"
        seal.parent.mkdir()
        seal.write_text("{}")
        self.audit["predictions"] = {"seal_sha256": digest(seal)}
        (self.runs / "predict-audit.json").write_text(json.dumps(self.audit))
        return seal

    def test_round_trip_and_tamper_for_both_phases(self):
        for phase in ("train", "predict"):
            with self.subTest(phase=phase):
                if phase == "predict":
                    self.add_predictions()
                item = self.runs / phase / "artifact.bin"
                item.write_bytes(b"abc")
                stamp = self.cli("seal", phase, CORE, ".")
                receipt = f"{phase}-return.json"
                self.assertEqual(stamp, digest(self.app / receipt))
                copy = self.root / phase
                shutil.copytree(self.app, copy)
                self.assertEqual(self.cli("check", phase, CORE, copy), stamp)
                data = json.loads((copy / receipt).read_text())
                expected = {
                    p.relative_to(self.runs).as_posix(): digest(p)
                    for p in self.runs.rglob("*")
                    if p.is_file()
                }
                self.assertEqual(
                    data,
                    dict(
                        schema="ws41.return.v1", phase=phase, core=CORE, files=expected
                    ),
                )
                self.assertIn(
                    "Return files differ",
                    self.cli("check", phase, "b" * 64, copy, code=1),
                )
                target = copy / "runs" / phase / item.name
                target.write_bytes(b"xyz")
                for action in ("check", "seal"):
                    self.assertIn(
                        "Return files differ",
                        self.cli(action, phase, CORE, copy, code=1),
                    )
                self.assertEqual(stamp, digest(copy / receipt))
                target.unlink()
                self.assertIn(
                    "Return files differ", self.cli("check", phase, CORE, copy, code=1)
                )

    def test_audit_gate_precedes_sealing(self):
        for invalid in ({"test_labels_opened": True}, {"training": {"epochs": 64}}):
            (self.runs / "train-audit.json").write_text(
                json.dumps(self.audit | invalid)
            )
            self.assertIn("Invalid audit", self.cli("seal", "train", CORE, ".", code=1))
        (self.runs / "train-audit.json").write_text(json.dumps(self.audit))
        self.trained.write_text('{"changed": true}')
        self.assertIn("Training changed", self.cli("seal", "train", CORE, ".", code=1))
        self.trained.write_text("{}")
        seal = self.add_predictions()
        self.assertIn(
            "Prediction already present", self.cli("seal", "train", CORE, ".", code=1)
        )
        seal.write_text('{"changed": true}')
        self.assertIn(
            "Prediction changed", self.cli("seal", "predict", CORE, ".", code=1)
        )
        self.assertFalse(list(self.app.glob("*-return.json")))

    def test_unfinished_files_and_symlinks_block_seal(self):
        tmp = self.runs / "train/model.pt.partial"
        tmp.touch()
        self.assertIn(
            "Unfinished artifact", self.cli("seal", "train", CORE, ".", code=1)
        )
        tmp.unlink()
        (self.runs / "other").symlink_to(self.trained)
        self.assertIn(
            "Unexpected symlink", self.cli("seal", "train", CORE, ".", code=1)
        )
        self.assertFalse((self.app / "train-return.json").exists())

    def test_release_checks_prediction_inputs_only_in_second_phase(self):
        archives = {}
        for name in ("train.sha256", "wheelhouse.sha256", "predict.sha256"):
            marker = self.root / name
            marker.write_text(name)
            archives[name] = digest(marker)
        (self.app / "release.json").write_text(json.dumps({"archives": archives}))
        self.cli("inputs", "predict")
        (self.root / "predict.sha256").write_text("wrong")
        self.cli("inputs", "train")
        self.assertIn(
            "Archive identity mismatch: predict", self.cli("inputs", "predict", code=1)
        )
        (self.root / "train.sha256").write_text("wrong")
        self.assertIn(
            "Archive identity mismatch: train", self.cli("inputs", "train", code=1)
        )

    def test_monitor_forwards_module_argv_and_exit_status(self):
        (self.app / "synthetic.py").write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "Path('argv.json').write_text(json.dumps(sys.argv[1:]))\n"
            "sys.exit(int(sys.argv[-1]))\n"
        )
        log = self.runs / "monitor.jsonl"
        expected = []
        for stage, rc in (("train", 0), ("resume", 17), ("predict", 2)):
            with self.subTest(stage=stage):
                args = [
                    "predict" if stage == "predict" else "train",
                    "--output",
                    "path with space",
                ]
                if stage == "resume":
                    args.append("--resume")
                args.append(str(rc))
                self.cli("monitor", stage, "-m", "synthetic", *args, code=rc)
                self.assertEqual(json.loads((self.app / "argv.json").read_text()), args)
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                expected.append((stage, rc))
                self.assertEqual(
                    [(r["stage"], r["exit"]) for r in rows if r["exit"] is not None],
                    expected,
                )
