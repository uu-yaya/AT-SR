"""从准备入口故障注入，核对修复范围、持久化回执和后续复用。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml

from tests.test_raw_audit import RawFixture
from tests.test_research_replay import ReplayFixture
from utils.experiment.inputs.build import main
from utils.io import read, save, sha


def run_recovery(case, cfg, refs, *, blocked=False, approval=None):
    args = ["--experiment", str(cfg), "--recover", *map(str, refs)]
    if approval:
        args.extend(["--approved-weights", approval])
    with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
        if blocked:
            with case.assertRaises(SystemExit):
                main(args)
        else:
            main(args)
    path = Path(out.getvalue().strip())
    case.assertTrue(path.is_file(), err.getvalue())
    result = read(path)
    case.assertEqual(result["ok"], not blocked)
    return result


class Recovery(ReplayFixture):
    def recover(self, *refs, blocked=False, approval=None):
        return run_recovery(
            self, self.cfg, refs or [self.ref], blocked=blocked, approval=approval
        )

    def test_t21_cache_is_local_and_reuse_is_quiet(self):
        rows = self.start("C4", "C5", "C6", "C13")
        files = {
            self.root / r[k] for r in rows for k in ("observable", "evaluation_only")
        }
        initial = {p: (sha(p), p.stat().st_mtime_ns) for p in files}
        r = next(r for r in rows if r["condition"] == "C5")
        bad = self.root / r["observable"]
        bad.write_bytes(b"damaged")
        with patch("numpy.random.default_rng", side_effect=AssertionError):
            result = self.recover()
            self.assertEqual(result["state"], "restored")
            self.assertEqual(result["rebuilt"], [r["observable"]])
            self.assertEqual(
                Path(result["differences"][0]["backup"]).read_bytes(), b"damaged"
            )
            self.assertEqual(len(result["reused"]), 11)
            self.assertEqual(
                [i["input_id"] for i in result["rechecked"]], [r["input_id"]]
            )
            self.assertEqual(sha(bad), initial[bad][0])
            self.assertTrue(
                all(initial[p] == (sha(p), p.stat().st_mtime_ns) for p in files - {bad})
            )
            self.assertEqual(self.recover()["state"], "reused")
            self.replay("--reuse")

    def test_t21_shared_masks_cross_conditions_but_do_not_rebuild_clean_files(self):
        self.start("C1", "C2", "C15", stage="--missing-manifests")
        missing = self.ref
        self.start("C14", stage="--missing-manifests")
        whole = self.ref
        rows = self.start("C3", "C4", "C5", "C6", "C7", "C13")
        for key, condition in zip(rows[0]["screening"], ("C1", "C2")):
            p = self.root / "Verify/missing/manifests" / (key + ".json")
            old = sha(p)
            save(p, {})
            with patch("numpy.random.default_rng", side_effect=AssertionError):
                result = self.recover(self.ref, missing, whole)
            self.assertEqual(sha(p), old)
            self.assertEqual(result["rebuilt"], [str(p.relative_to(self.root))])
            self.assertEqual(
                {r["condition"] for r in result["rechecked"]},
                {condition, "C3", "C4", "C5", "C6", "C7", "C13"},
            )
            self.assertEqual(len(result["rechecked"]), 7)
            self.assertEqual(len(result["reused"]), 23)
            self.assertEqual(len(result["pairs"]), 3)
            self.replay("--reuse")
        for ref, condition in ((whole, "C14"), (missing, "C15")):
            row = next(
                i
                for i in read(read(ref)["artifact"])["inputs"]
                if i["condition"] == condition
            )
            p = self.root / "Verify/missing/manifests" / (row["miss_id"] + ".json")
            p.unlink()
            result = self.recover(self.ref, missing, whole)
            self.assertEqual([r["condition"] for r in result["rechecked"]], [condition])
            self.assertEqual(len(result["rebuilt"]), 1)

    def test_missing_trust_blocks_changes_and_preserves_damaged_file(self):
        rows = self.start("C5")
        bad = self.root / rows[0]["evaluation_only"]
        bad.write_bytes(b"failure")
        prior = Path(self.gen["acceptance"]["path"])
        prior.rename(self.base / "saved")
        r = self.recover(blocked=True)
        self.assertIn(prior.name, r["failure"])
        self.assertEqual(r["rebuilt"], [])
        self.assertFalse(prior.exists())
        self.assertEqual(bad.read_bytes(), b"failure")
        (self.base / "saved").rename(prior)
        self.assertEqual(self.recover()["state"], "restored")

    def test_t22_relocate_preserves_identity_and_fails_closed_across_modes(self):
        self.start("C4", "C13")
        alt = self.base / "moved"
        self.root.rename(alt)
        spec = yaml.safe_load(self.cfg.read_bytes())
        spec["p0"]["artifacts"] = str(alt)
        self.cfg.write_text(yaml.safe_dump(spec))
        result = self.recover()
        self.assertEqual(result["state"], "reused")
        self.assertEqual(len(self.replay("--reuse")[1]["inputs"]), 6)
        for mode in ("Debug", "Formal"):
            spec["p0"]["mode"] = mode
            self.cfg.write_text(yaml.safe_dump(spec))
            blocked = self.recover(blocked=True)
            self.assertFalse(blocked["reused"])
            self.assertFalse((alt / mode).exists())

    def test_t22_updated_weights_keep_uniform_hit_and_recheck_pairs(self):
        rows = self.start("C4", "C5", "C13")
        original = {r["input_id"] for r in rows if r["condition"] == "C13"}
        files = [self.root / r["observable"] for r in rows if r["condition"] == "C13"]
        stamps = [p.stat().st_mtime_ns for p in files]
        weights = self.base / "weights.json"
        save(weights, dict(version="updated", weights=[1 / 16] * 16 + [0]))
        blocked = self.recover(blocked=True)
        self.assertEqual(len(blocked["reused"]), 3)
        self.assertEqual({r["condition"] for r in blocked["blocked"]}, {"C4", "C5"})
        self.recover(approval="a" * 64, blocked=True)
        result = self.recover(approval=sha(weights))
        new_ref = Path(result["new_generation"])
        updated = read(new_ref)
        generation = read(updated["artifact"])
        inputs = generation["inputs"]
        weighted = [s for s in generation["selections"] if s["group"] == "weighted"]
        self.assertEqual(len(weighted), 3)
        for selection in weighted:
            self.assertEqual(selection["weights"][-1], 0)
            self.assertGreater(selection["excluded_zero"], 0)
            self.assertTrue(all(j != 16 for _, j, _ in selection["points"]))
        self.assertEqual(
            {r["input_id"] for r in inputs if r["condition"] == "C13"}, original
        )
        self.assertEqual(stamps, [p.stat().st_mtime_ns for p in files])
        self.assertFalse(
            {i["input_id"] for i in inputs if i["condition"] != "C13"}
            & {r["input_id"] for r in rows}
        )
        self.assertEqual(len(result["regenerated"]), 6)
        self.assertEqual(len(result["reused"]), 3)
        self.assertEqual(len(result["pairs"]), 3)
        self.assertEqual(updated["generation"]["directions_generated"], 3)
        self.assertEqual(updated["generation"]["selections_generated"], 3)
        self.assertEqual(updated["generation"]["generated"], 0)
        self.assertTrue(all(p["state"] == "passed" for p in result["pairs"]))
        self.assertEqual(self.recover(new_ref)["state"], "reused")
        weights.unlink()
        self.assertEqual(len(self.recover(new_ref, blocked=True)["reused"]), 3)
        spec = yaml.safe_load(self.cfg.read_bytes())
        spec["p0"]["conditions"] = ["C13"]
        spec["p0"].pop("fixture_weights")
        self.cfg.write_text(yaml.safe_dump(spec))
        self.ref = new_ref
        self.assertEqual(len(self.replay("--reuse")[1]["inputs"]), 3)
        original_digest = sha(files[0])
        files[0].write_bytes(b"bad")
        result = self.recover(new_ref)
        self.assertEqual(sha(files[0]), original_digest)
        self.assertEqual(len(result["rechecked"]), 1)
        self.assertEqual(len(result["reused"]), 2)

    def test_t22_split_union_and_bad_mapping_do_not_touch_good_sources(self):
        import shutil

        info = read(self.base / "sources.json")
        for split, video in [("train", 2), ("test", 3)]:
            event = dict(
                info["roster"]["validation"][0], video=video, file=f"{split}.npz"
            )
            shutil.copyfile(self.base / "100.npz", self.base / event["file"])
            info["roster"][split] = [event]
        save(self.base / "sources.json", info)
        self.options["splits"] = ["train", "validation", "test"]
        self.start("C1", stage="--missing-manifests")
        path = self.base / "sources.json"
        info["roster"]["test"][0]["anchor"] = 371
        save(path, info)
        mismatch = self.recover(blocked=True)
        self.assertEqual({r["split"] for r in mismatch["blocked"]}, {"test"})
        self.assertEqual(len(mismatch["reused"]), 6)
        self.assertEqual(
            {r["resource"] for r in mismatch["differences"]}, {"partition"}
        )
        info["roster"]["test"][0]["anchor"] = 100
        info["version"] = "unknown"
        save(path, info)
        self.assertFalse(self.recover(blocked=True)["reused"])
        info["version"] = "toy-v1"
        info["roster"]["test"][0]["file"] = "moved.npz"
        (self.base / "test.npz").rename(self.base / "moved.npz")
        save(path, info)
        self.assertEqual(len(self.recover()["reused"]), 9)
        self.replay("--reuse")

        def change(file, field):
            path = self.base / file
            with np.load(path) as current:
                arr = dict(current)
            arr[field].flat[0] += 9
            np.savez(path, **arr)

        change("moved.npz", "ball")
        first = self.recover(blocked=True)
        self.assertEqual({r["split"] for r in first["blocked"]}, {"test"})
        self.assertEqual(len(first["reused"]), 6)
        self.assertTrue(first["status"]["test"]["human"])
        self.assertFalse(first["status"]["test"]["ball"])
        change("100.npz", "xy")
        change("moved.npz", "persons")
        both = self.recover(blocked=True)
        self.assertEqual(
            {i["resource"] for i in both["differences"]}, {"human", "ball", "mapping"}
        )
        self.assertEqual(len(both["reused"]), 3)
        self.assertTrue(both["status"]["train"]["paired"])

    def test_no_trusted_sources_cannot_create_partial_repair(self):
        rows = self.start("C4", "C5", "C13")
        broken = self.root / rows[0]["observable"]
        broken.write_bytes(b"truncated")
        origin = self.base / "100.npz"
        prior = origin.read_bytes()
        origin.unlink()
        result = self.recover(blocked=True)
        self.assertEqual(len(result["blocked"]), 9)
        self.assertEqual(broken.read_bytes(), b"truncated")
        self.assertFalse(result["rebuilt"])
        origin.write_bytes(prior)
        self.assertEqual(self.recover()["state"], "restored")
        self.assertEqual(self.recover()["state"], "reused")

    def test_t21_omitted_consumers_block_shared_write(self):
        self.start("C2", stage="--missing-manifests")
        c2 = self.ref
        self.start("C3")
        c3 = self.ref
        rows = self.start("C6")
        key = rows[0]["screening"][1]
        path = self.root / "Verify/missing/manifests" / (key + ".json")
        save(path, {"damaged": True})
        report = self.recover(blocked=True)
        self.assertEqual(read(path), {"damaged": True})
        self.assertEqual(
            {x["binding"] for x in report["missing_receipts"]},
            {read(ref)["acceptance"]["binding"] for ref in (c2, c3)},
        )
        self.assertEqual(self.recover(self.ref, c2, c3)["state"], "restored")

    def test_missing_c14_retains_independent_c15_but_never_renews_approval(self):
        self.start("C15", stage="--missing-manifests")
        other = self.ref
        self.start("C14", stage="--missing-manifests")
        link = self.gen["acceptance"]
        p = Path(link["path"])
        ref = p.parent / (link["binding"] + ".ref")
        for file in (p, ref):
            file.unlink()
        report = self.recover(self.ref, other, blocked=True)
        self.assertEqual([r["condition"] for r in report["reused"]], ["C15"] * 3)
        self.assertEqual([r["condition"] for r in report["blocked"]], ["C14"] * 3)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.start("C14", stage="--missing-manifests")
        self.assertFalse(p.exists())
        self.assertFalse(ref.exists())

    def test_manifest_direction_and_bindings(self):
        rows = self.start("C5")
        r = rows[0]
        for item, directory, kind in [
            (r["screening"][0], "missing", "miss_id"),
            (r["off_id"], "offsets", "off_id"),
            (r["direction_id"], "directions", "direction_id"),
        ]:
            root = self.root / "Verify" / directory
            doc = (
                root
                / ("records" if kind == "direction_id" else "manifests")
                / (item + ".json")
            )
            binding = next(
                p for p in (root / "bindings").glob("*.json") if read(p)[kind] == item
            )
            for p in (doc, binding):
                before = sha(p)
                save(p, None)
                result = self.recover()
                self.assertEqual(sha(p), before)
                self.assertEqual(result["rebuilt"], [str(p.relative_to(self.root))])
                self.replay("--reuse")

    def test_mixed_projection_rejects_regeneration_before_sampling_and_ambiguous_source(
        self,
    ):
        self.start("C4", "C13")
        spec = yaml.safe_load(self.cfg.read_bytes())
        spec["p0"]["conditions"] = ["C13"]
        self.cfg.write_text(yaml.safe_dump(spec))
        self.rejected("projection", "--regenerate")
        spec["p0"]["fixture"] = "dummy"
        self.cfg.write_text(yaml.safe_dump(spec))
        self.rejected("one source", "--reuse")

    def test_damaged_compression_stream_is_recorded_and_recoverable(self):
        from struct import unpack_from
        from zipfile import ZipFile

        row = self.start("C5")[0]
        file = self.root / row["observable"]
        digest = sha(file)
        with ZipFile(file) as archive:
            start = archive.getinfo("xy.npy").header_offset
        data = bytearray(file.read_bytes())
        pos = start + 30 + sum(unpack_from("<HH", data, start + 26))
        data[pos] |= 6
        file.write_bytes(data)
        self.rejected("Error|DEFLATE|CRC", "--reuse")
        self.assertTrue(
            list((self.base / "workdir/inputs/reuse").glob("*/failure.json"))
        )
        self.assertEqual(self.recover()["rebuilt"], [row["observable"]])
        self.assertEqual(sha(file), digest)

    def test_reuse_waits_for_verification_and_rollback(self):
        import subprocess
        import sys

        bad = self.root / self.start("C5")[0]["observable"]
        bad.write_bytes(b"bad")
        launched = []

        def check(*args, **kw):
            self.assertNotEqual(bad.read_bytes(), b"bad")
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "utils.experiment.inputs.build",
                    "--experiment",
                    str(self.cfg),
                    "--reuse",
                    str(self.ref),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            launched.append(p)
            with self.assertRaises(subprocess.TimeoutExpired):
                p.wait(timeout=1.5)
            raise ValueError("simulated failed post-check")

        with patch("utils.experiment.inputs.recovery.verify_batch", side_effect=check):
            result = self.recover(blocked=True)
        self.assertIn("post-check", result["failure"])
        self.assertFalse(result["rebuilt"])
        self.assertEqual(bad.read_bytes(), b"bad")
        stdout, stderr = launched[0].communicate(timeout=15)
        self.assertEqual(launched[0].returncode, 2, stderr)
        self.assertFalse(stdout)
        self.assertEqual(self.recover()["state"], "restored")

    def test_untrusted_record_order_does_not_hide_independent_batches(self):
        self.start("C14", stage="--missing-manifests")
        whole = self.ref
        Path(self.gen["acceptance"]["path"]).unlink()
        original = self.cfg.read_bytes()
        self.start("C15", stage="--missing-manifests")
        mid = self.ref
        self.start("C4", "C13")
        pair = self.ref
        for refs in [(pair, whole, mid), (whole, mid, pair)]:
            result = self.recover(*refs, blocked=True)
            self.assertEqual(len(result["reused"]), 9)
            self.assertEqual(
                {r["condition"] for r in result["reused"]}, {"C4", "C13", "C15"}
            )
            self.assertEqual([r["condition"] for r in result["blocked"]], ["C14"] * 3)
            self.assertFalse(result["rebuilt"])
            self.cfg.write_bytes(original)

    def test_derived_summary_is_reassembled_only_from_approved_details(self):
        for stage, conds in [
            ("--offset-inputs", ("C4", "C5", "C13")),
            ("--missing-manifests", ("C1", "C2")),
            ("--check-c14", ("C14",)),
        ]:
            self.start(*conds, stage=stage)
            path = Path(self.gen["artifact"])
            original = path.read_bytes()
            bad = read(path)
            bad["totals"] = []
            save(path, bad)
            self.rejected("generation", "--reuse")
            with patch("numpy.random.default_rng", side_effect=AssertionError):
                report = self.recover()
                self.assertEqual(
                    report["rebuilt"], [str(path.relative_to(self.root.resolve()))]
                )
                self.assertEqual(path.read_bytes(), original)
                path.unlink()
                self.assertEqual(self.recover()["state"], "restored")
                self.assertEqual(path.read_bytes(), original)
                self.replay("--reuse")

    def test_c14_trace_is_verified_and_restored_from_original(self):
        row = self.start("C14", stage="--check-c14")[0]
        path = self.root / row["trace"]["detail"]
        before = sha(path)
        path.write_bytes(b"bad")
        self.rejected("trace", "--reuse")
        result = self.recover()
        self.assertEqual(result["rebuilt"], [row["trace"]["detail"]])
        self.assertEqual(sha(path), before)
        self.replay("--reuse")

    def test_upgrade_pairs_after_replay_before_publish(self):
        self.start("C4", "C13")
        self.check_upgrade_order(self.ref)

    def test_separate_upgrade_pairs_after_replay_before_publish(self):
        self.start("C13")
        uniform = self.ref
        self.start("C4")
        self.check_upgrade_order(self.ref, uniform)

    def check_upgrade_order(self, *refs):
        from utils.experiment.inputs import dependencies, reconstruction

        accepted = self.root / "Verify/accepted"

        def snapshot():
            return {p.name: sha(p) for p in accepted.iterdir() if p.suffix != ".lock"}

        old = snapshot()
        weights = self.base / "weights.json"
        save(weights, dict(version="next", weights=[1 / 16] * 16 + [0]))
        approval = sha(weights)
        prior = {i["input_id"] for i in self.data["inputs"]}
        verify = reconstruction.verify_batch
        pairs = dependencies.compare_pairs
        events = []

        def replay(source, cfg, root, baseline, **kw):
            verify(source, cfg, root, baseline, **kw)
            if any(
                i["input_id"] not in prior and i["condition"] == "C4"
                for i in baseline["inputs"]
            ):
                events.append("replayed")

        def compare(rows, selected):
            result = pairs(rows, selected)
            if any(r["C4"] not in prior for r in result):
                self.assertEqual(snapshot(), old)
                events.append("paired")
                if fail:
                    raise ValueError("post-replay pair failure")
                checked.extend(result)
            return result

        checked: list[dict] = []
        with (
            patch.object(reconstruction, "verify_batch", replay),
            patch.object(dependencies, "compare_pairs", compare),
        ):
            for fail in (True, False):
                events.clear()
                report = self.recover(*refs, approval=approval, blocked=fail)
                self.assertEqual(events, ["replayed", "paired"])
                if fail:
                    self.assertIn("post-replay pair failure", report["failure"])
                    self.assertEqual(snapshot(), old)
                    self.assertNotIn("new_generation", report)
                else:
                    self.assertEqual(len(checked), 3)
                    self.assertEqual(
                        read(report["new_generation"])["upgrade"]["pairs"], checked
                    )
                    self.assertEqual(report["pairs"], checked)
                    self.assertNotEqual(snapshot(), old)

    def test_separate_uniform_receipt_is_required_and_checked_on_weight_upgrade(self):
        uniform = self.start("C13")
        u = self.ref
        self.start("C4", "C5")
        weights = self.base / "weights.json"
        save(weights, dict(version="next", weights=[1 / 16] * 16 + [0]))
        missing = self.recover(approval=sha(weights), blocked=True)
        self.assertEqual(len(missing["missing_receipts"]), 1)
        result = self.recover(self.ref, u, approval=sha(weights))
        self.assertEqual(len(result["pairs"]), 3)
        self.assertTrue(all(p["state"] == "passed" for p in result["pairs"]))
        self.assertEqual(
            {r["input_id"] for r in result["reused"]}, {r["input_id"] for r in uniform}
        )
        self.assertEqual(len(result["regenerated"]), 6)

    def test_invalid_weight_never_reuses_weighted_and_old_consumer_is_archived(self):
        rows = self.start("C4", "C5", "C13")
        weight = self.base / "weights.json"
        save(weight, dict(version="bad", weights=[0] * 17))
        invalid = self.recover(approval=sha(weight), blocked=True)
        self.assertEqual(len(invalid["blocked"]), 6)
        self.assertEqual([i["condition"] for i in invalid["reused"]], ["C13"] * 3)
        save(weight, dict(version="new", weights=[1 / 16] * 16 + [0]))
        upgraded = self.recover(approval=sha(weight))
        original = Path(self.gen["acceptance"]["path"])
        digest = sha(original)
        path = (
            self.root / "Verify/missing/manifests" / (rows[0]["screening"][1] + ".json")
        )
        before = sha(path)
        path.write_bytes(b"damaged")
        after = self.recover(Path(upgraded["new_generation"]))
        self.assertEqual(len(after["rechecked"]), 3)
        self.assertEqual(len(after["pairs"]), 3)
        self.assertEqual(sha(path), before)
        self.assertEqual(sha(original), digest)

    def test_isolated_subset_keeps_global_video_partition_check(self):
        p = self.base / "sources.json"
        data = read(p)
        data["roster"]["test"] = [dict(data["roster"]["validation"][0], video=2)]
        save(p, data)
        self.start("C1", stage="--missing-manifests")
        data["roster"]["test"][0]["anchor"] = 371
        save(p, data)
        self.assertEqual(len(self.recover()["reused"]), 3)
        self.replay("--reuse")
        self.call("--regenerate", self.ref)
        data["roster"]["test"][0]["video"] = 1
        save(p, data)
        self.assertFalse(self.recover(blocked=True)["reused"])
        self.rejected("shared", "--reuse")

    def test_weight_unavailable_and_one_corrupt_uniform_cache_account_for_all_inputs(
        self,
    ):
        rows = self.start("C4", "C13")
        (self.base / "weights.json").unlink()
        path = (
            self.root / next(r for r in rows if r["condition"] == "C13")["observable"]
        )
        path.write_bytes(b"broken")
        result = self.recover(blocked=True)
        self.assertEqual(len(result["blocked"]), 4)
        self.assertEqual(len(result["reused"]), 2)
        self.assertEqual(
            {r["input_id"] for r in result["blocked"] + result["reused"]},
            {r["input_id"] for r in rows},
        )
        self.assertEqual(path.read_bytes(), b"broken")


class RawRecovery(RawFixture):
    def test_legal_zero_ball_then_both_raw_sources_fail_and_recover(self):
        ball = self.raw / "volleyball_ball_annotation/1/100.txt"
        ball.write_bytes(b"0 0\n" * 41)
        pose = self.raw / "joints/1/100.pickle"
        original = pose.read_bytes()
        self.sources["hashes"] = {
            str(p.relative_to(self.raw)): sha(p)
            for p in self.raw.rglob("*")
            if p.is_file()
        }
        save(self.root / "sources.json", self.sources)
        save(
            self.root / "protocol.json",
            dict(
                version="raw-synthetic",
                generator="PCG64",
                numpy="1.26.4",
                derivation="sha256-le32-v1",
                seeds=[36, 4, 5],
            ),
        )
        spec = self.cfg
        spec["p0"].update(
            conditions=["C1"], protocol="protocol.json", operation="resume"
        )
        cfg = self.root / "raw.yaml"
        cfg.write_text(yaml.safe_dump(spec))
        with redirect_stdout(StringIO()) as out:
            main(["--experiment", str(cfg), "--missing-manifests"])
        self.ref = Path(out.getvalue().strip())
        self.assertEqual(
            len(
                run_recovery(
                    self,
                    cfg,
                    [self.ref],
                )["reused"]
            ),
            3,
        )
        ball.unlink()
        first = run_recovery(self, cfg, [self.ref], blocked=True)
        self.assertTrue(first["status"]["train"]["human"])
        self.assertFalse(first["status"]["train"]["ball"])
        pose.unlink()
        both = run_recovery(self, cfg, [self.ref], blocked=True)
        self.assertFalse(both["status"]["train"]["human"])
        self.assertFalse(both["status"]["train"]["ball"])
        pose.write_bytes(original)
        ball.write_bytes(b"0 0\n" * 41)
        self.assertEqual(
            len(
                run_recovery(
                    self,
                    cfg,
                    [self.ref],
                )["reused"]
            ),
            3,
        )

        self.raw.rename(self.root / "moved")
        self.sources["raw_root"] = "moved"
        save(self.root / "sources.json", self.sources)
        self.assertEqual(len(run_recovery(self, cfg, [self.ref])["reused"]), 3)
        self.sources["version"] = "unregistered"
        save(self.root / "sources.json", self.sources)
        self.assertEqual(
            len(run_recovery(self, cfg, [self.ref], blocked=True)["blocked"]), 3
        )
