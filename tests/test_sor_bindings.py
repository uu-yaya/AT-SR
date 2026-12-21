"""稀疏清单正文仍在时，P3 必须核对实际使用的独立登记。"""

from pathlib import Path
from unittest import TestCase
import yaml
from utils.experiment import sor_cli
from utils.experiment.inputs import acceptance, dependencies
from utils.io import read, sha
from tests.test_sor_offsets import prepare, predict, score, source


class SparseChecks(TestCase):
    def test_actual_dependencies(self):
        f, prior = source(self, ["C4", "C7"], (100,))
        cfg = f.cfg.with_name("extra.yaml")
        cfg.write_text(
            yaml.safe_dump(
                dict(
                    schema="atsr.sor.extra.v1",
                    mode="Verify",
                    scope="synthetic-Verify",
                    split="test",
                    purpose="2.2A",
                    conditions=["C7"],
                    batch_receipt=str(f.receipt),
                    batch_sha256=sha(f.receipt),
                )
            )
        )

        def supplement(blocked=None):
            return f.cli(
                sor_cli.inputs, "--prepare-sor-c7", "--experiment", cfg, blocked=blocked
            )

        ticket = supplement()
        extra = f.cli(sor_cli.predict, "--sor-c7", ticket, "--run-name", "B")
        paths = []

        def prep(n, draw, blocked=None):
            return prepare(
                f,
                None if n == 1 else prior,
                "2.1" if n == 0 else "2.2A",
                [["C4"], ["C7"], ["C4", "C7"]][n],
                draws=[draw],
                blocked=blocked,
                **(dict(c7_run=str(extra)) if n else {}),
            )

        for i in range(3):
            paths.append(predict(f, prep(i, 1), "BLCE" if i else "O2"))
        other = predict(f, prep(2, 2), "BLCE")
        path = Path(read(f.receipt)["batch"]["path"])
        root = path.parents[2]
        row = next(
            x for x in read(path)["inputs"] if x["condition"] == "C7" and x["draw"] == 1
        )
        sparse = acceptance.records(root, [row])
        bindings = [
            root / name
            for _, name, _, _ in dependencies.documents(dict(sparse=sparse))
            if "/bindings/" in name
        ]
        self.assertEqual(len(bindings), 4)
        for binding in bindings:
            with self.subTest(file=binding.name):
                old = binding.read_bytes()
                try:
                    binding.unlink()
                    supplement("bindings")
                    for i, run in enumerate(paths):
                        prep(i, 1, "bindings")
                        score(
                            f, run, stage="blce" if i else "offsets", blocked="bindings"
                        )
                    self.assertEqual(read(score(f, other, stage="blce"))["actual"], 2)
                    prep(2, 2)
                finally:
                    binding.write_bytes(old)
                for i, run in enumerate(paths):
                    self.assertTrue(
                        read(score(f, run, stage="blce" if i else "offsets"))["ok"]
                    )
