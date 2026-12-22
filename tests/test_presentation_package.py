"""出包编排、校验、中断与恢复。外部校样须单独提供包和早先锁定的摘要。"""

from argparse import Namespace
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.io import read, save, sha
from utils.experiment import presentation as p
from utils.experiment import presentation_bundle as b
from utils.experiment import presentation_package as pkg
from utils.experiment import presentation_proof as proof


class Layout(unittest.TestCase):
    def test_new_objects_and_independent_sequences(self):
        rows = [
            b.record("first", "table", parts=["a.tex", "b.tex"]),
            b.record("plot", "figure"),
            b.record("case", "figure", omit="no eligible member"),
            b.record("added", "figure"),
            b.record("extra", "table"),
        ]
        plan = b.layout(rows)
        self.assertEqual([r["number"] for r in plan["items"]], [1, 1, None, 2, 2])
        self.assertEqual(plan["pages"], 5)
        self.assertNotIn("case/", b.body(plan))
        self.assertEqual(plan["counts"], dict(table=2, figure=2))
        self.assertEqual(b.layout(rows[::-1])["items"][0]["pages"], [1])

    def test_invalid_or_duplicate_registration(self):
        for k in ("../case", "a/b", "x\\input"):
            with self.assertRaises(ValueError):
                b.record(k, "figure")
        with self.assertRaises(ValueError):
            b.layout([b.record("x", "figure"), b.record("x", "table")])
        with self.assertRaises(ValueError):
            b.record("x", "figure", omit="empty", parts=["figure.tex"])
        with self.assertRaises(ValueError):
            b.record("x", "table", parts=[])

    def test_continuation_exact_units_and_label(self):
        summary = {k: dict(mca=dict(mean=0.25, sd=None)) for k in p.COLUMNS[:-1]}
        summary[p.COLUMNS[-1]] = dict(mean=-0.00001, sd=None)
        data = dict(
            order=list(p.NAMES), table59a={k: dict(summary=summary) for k in p.NAMES}
        )
        s = p.render(data, p.caption(1))
        for cut in (0, len(p.NAMES), True):
            with self.assertRaises(ValueError):
                b.split_table(s, cut)
        first, second = b.split_table(s, 4)
        self.assertEqual((first + second).count(r"\label"), 1)
        self.assertIn(r"\thetable（续）", second)
        self.assertIn(p.HEADER, second)
        self.assertNotIn("−0.000", first + second)
        self.assertEqual(sum(" & " in line for line in second.splitlines()), 6)
        self.assertEqual(p.number(0.0005, None, True), "+0.001")
        self.assertEqual(p.number(-0.5, 0.125, True), "−0.500 ± 0.125")

    def test_no_eligible_after_selection_test(self):
        rows = []
        for c in ("C5", "C6"):
            group = b.cases.population(["101", "100"], [-1.0, -1.0])
            rows.append(dict(condition=c, figure20=group, codes=["101", "100"]))
        data = dict(
            rounds=rows,
            roster=[1, 2],
            assignment=[0, 0],
            selection={"chosen": [1, 2]},
            examples=[1, 2],
        )
        b.empty_fixture(data)
        self.assertFalse(data["selection"]["chosen"])
        self.assertEqual(len(data["selection"]["omitted"]), 2)
        self.assertEqual(data["rounds"][0]["before_fixture"]["still_wrong"]["lower"], 1)
        self.assertIsNone(b.case_plot.caption(data)["reference"])

    def test_image_area_font_substitution(self):
        proof.font_check(
            [dict(font="SimSun", size=9), dict(font="TimesNewRomanPSMT", size=9)], False
        )
        for name, size, figure in (
            ("DejaVuSans", 9, True),
            ("SimHei", 9, False),
            ("Arial", 6, True),
        ):
            with self.assertRaises(ValueError):
                proof.font_check([dict(font=name, size=size)], figure)


class Version(unittest.TestCase):
    def setUp(self):
        parent = TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        self.path = Path(parent.name).resolve()

    def test_missing_font_and_web_of_files(self):
        with self.assertRaises(FileNotFoundError):
            pkg.template_files(self.path)
        for name in ("caption", "saved", "legacy"):
            save(self.path / name, {"value": 1, "key": name})
        pins = pkg.inventory(self.path)
        changed = self.path / "saved"
        changed.write_bytes((self.path / "legacy").read_bytes())
        with self.assertRaisesRegex(ValueError, "saved"):
            pkg.compare(self.path, pins)
        changed.unlink()
        with self.assertRaisesRegex(ValueError, "saved"):
            pkg.compare(self.path, pins)
        changed.symlink_to(self.path / "legacy")
        with self.assertRaisesRegex(ValueError, "链接"):
            pkg.inventory(self.path)

    def test_keyboard_interrupt_keeps_pending_files(self):
        def interrupt(out, args, state):
            (out / "staging").mkdir()
            state.update(step="proof")
            save(out / "staging" / "partial.json", {"ok": False})
            raise KeyboardInterrupt()

        with patch.object(pkg, "build", side_effect=interrupt):
            fail = pkg.transaction(
                Namespace(output_root=self.path, check=None, recover=None)
            )
        self.assertEqual(fail.name, "failure.json")
        self.assertEqual(read(fail)["step"], "proof")
        self.assertTrue((fail.parent / "staging" / "partial.json").is_file())
        self.assertFalse(fail.with_name("verification.json").exists())

    def test_bad_pin_and_unsuitable_scope(self):
        r = self.path / "verification.json"
        save(r, dict(schema=pkg.SCHEMA, mode="Formal"))
        for pin in (sha(r), "0" * 64):
            with self.assertRaises(ValueError):
                pkg.verify(r, pin)

    @unittest.skipUnless(
        os.getenv("ATSR_PROOF_RECEIPT"), "需提供已独立锁定的 P7 合成包"
    )
    def test_recover_and_mutations(self):
        receipt = Path(os.environ["ATSR_PROOF_RECEIPT"])
        pin = os.environ["ATSR_PROOF_SHA256"]
        d = pkg.verify(receipt, pin)
        args = Namespace(
            check=None, recover=receipt, recover_sha256=pin, output_root=self.path
        )
        new = pkg.transaction(args)
        self.assertNotEqual(new.parent, receipt.parent)
        self.assertEqual(pkg.verify(new, sha(new))["files"], d["files"])
        self.assertEqual(sha(receipt), pin)
        bad = self.path / "moved"
        bad.mkdir()
        local = bad / "verification.json"
        shutil.copyfile(receipt, local)
        shutil.copytree(receipt.parent / "bundle", bad / "bundle")
        pkg.verify(local, pin)
        for k in (
            "recognition-main/detail.json",
            "confusion-c5/caption.json",
            "proof/proof.pdf",
            "proof/page-1-gray.png",
        ):
            f = bad / "bundle" / k
            raw = f.read_bytes()
            if k.endswith("json"):
                f.write_bytes(raw + b" ")
            else:
                f.unlink()
            with self.assertRaisesRegex(ValueError, k):
                pkg.verify(local, pin)
            f.write_bytes(raw)
        self.assertEqual(pkg.verify(local, pin)["files"], d["files"])


if __name__ == "__main__":
    unittest.main()
