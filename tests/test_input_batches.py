"""从准备入口验证批次边界、共享清单及统计分母。测试种子与观测均为合成。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from tests.test_research_replay import ReplayFixture
from utils.experiment.inputs.build import main
from utils.io import read, save, sha


class InputBatches(ReplayFixture):
    def batch(
        self, experiments, *refs, plan=False, blocked=False, restore=False, **options
    ):
        request = self.base / "request.json"
        save(
            request,
            dict(experiments=experiments, receipts=list(map(str, refs)), **options),
        )
        action = (
            "--plan-batch"
            if plan
            else "--restore-batch"
            if restore
            else "--verify-batch"
        )
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            try:
                main(["--experiment", str(self.cfg), action, str(request)])
            except SystemExit as exit:
                self.assertEqual(exit.code, 2)
                self.assertTrue(blocked, err.getvalue())
        file = Path(out.getvalue().strip())
        self.assertTrue(file.is_file(), err.getvalue())
        report = read(file)
        self.assertEqual(report["ok"], not blocked, report.get("failure"))
        return report

    def test_relabeled_generation_is_rejected_before_the_arrays_are_replayed(self):
        import yaml
        from utils.experiment.inputs.build import fingerprint

        self.as_test((100,))
        self.start("C5")
        receipt = read(self.ref)
        spec = receipt["experiment"]
        spec["p0"]["conditions"] = ["C4"]
        self.cfg.write_text(yaml.safe_dump(spec))
        receipt["config_sha256"] = sha(self.cfg)
        self.ref = self.base / (fingerprint(receipt) + ".json")
        save(self.ref, receipt)
        for operation in ("--replay", "--reuse"):
            with self.subTest(operation=operation):
                self.rejected("registered generation", operation)

    def test_plan_has_separate_cumulative_rosters_and_no_results(self):
        self.options["splits"] = ["test"]
        roster = read(self.base / "sources.json")
        roster["roster"] = {"test": roster["roster"]["validation"]}
        save(self.base / "sources.json", roster)
        self.start("C0", stage="--missing-manifests")
        for names, expected, n in [
            (["local"], 40, 53480),
            (["local", "C13"], 43, 57491),
            (["local", "C13", "C15"], 46, 61502),
        ]:
            r = self.batch(names, plan=True)
            self.assertEqual(
                [x["versions"] for x in r["plan"]["experiments"][:9]],
                [16, 13, 13, 27, 9, 16, 16, 15, 10],
            )
            self.assertEqual(r["plan"]["versions"], expected)
            self.assertEqual(r["plan"]["protocol_records"], n)
            self.assertEqual(r["plan"]["expected_records"], expected)
            self.assertIsNone(r["actual"])
            self.assertFalse(r["formal"])
        self.assertFalse((self.root / "Verify/batches").exists())

    def test_t03_validation_actual_reuse_and_special_separation(self):
        self.start("C0", stage="--missing-manifests")
        clean = self.ref
        self.start("C14", stage="--check-c14")
        special = self.ref
        self.start("C3", "C4")
        original = self.ref
        a = self.batch(["1.3A"], clean, original)
        self.assertEqual(a["actual"]["records"], 7)
        self.start("C5")
        r = self.batch(
            ["1.3A", "2.3A2"], clean, original, self.ref, special=str(special)
        )
        self.assertEqual(r["actual"]["versions"], 10)
        self.assertEqual(r["actual"]["records"], 10)
        self.assertEqual(r["special"]["records"], 3)
        self.assertEqual(r["actual"]["experiments"]["2.3A2"]["reused"], 7)
        self.assertEqual(
            a["actual"]["experiments"]["1.3A"]["members"],
            r["actual"]["experiments"]["1.3A"]["members"],
        )
        data = read(r["batch"]["path"])
        self.assertEqual(len(data["inputs"]), 10)
        self.assertEqual(len(data["originals"]), 1)
        self.assertEqual(
            {row["condition"] for row in data["inputs"]}, {"C0", "C3", "C4", "C5"}
        )
        applied = {row["miss_id"] for row in data["inputs"]}
        self.assertNotIn("C2", r["plan"]["conditions"])
        self.assertTrue(
            all(
                row["screening"][1] not in applied
                for row in data["inputs"]
                if row["condition"] != "C0"
            )
        )
        same = self.batch(
            ["2.3A2", "1.3A"], self.ref, original, clean, special=str(special)
        )
        self.assertEqual(same["batch"], r["batch"])
        self.assertEqual(same["actual"]["experiments"]["2.3A2"]["reused_from_1.3A"], 7)
        self.assertTrue(same["revalidated"])
        self.batch(["2.3A2"], clean, original, blocked=True)
        self.batch(["1.3A"], clean, original, special, blocked=True)

    def as_test(self, anchors=(100, 200)):
        self.register(anchors)
        self.options["splits"] = ["test"]
        path = self.base / "sources.json"
        save(
            path,
            dict(version="toy-v1", roster={"test": read(path)["roster"]["validation"]}),
        )

    def test_mixed_receipt_clean_projection_only_binds_version(self):
        self.as_test((100,))
        self.start("C0", "C1", "C2", "C15", stage="--missing-manifests")
        p = self.base / "protocol.json"
        for spec in (self.seeds, {"version": self.seeds["version"]}):
            save(p, spec)
            self.assertEqual(self.batch(["C0"], self.ref)["actual"]["records"], 1)
        self.batch(["C0", "C1"], self.ref, blocked=True)
        save(p, {"version": "another"})
        self.batch(["C0"], self.ref, blocked=True)
        save(p, dict(self.seeds, seeds=[9, 8, 7]))
        self.batch(["C0", "C1"], self.ref, blocked=True)

    def test_t24_count_points_once_and_reject_same_size_substitution(self):
        from collections import Counter
        from statistics import mean, stdev
        from unittest.mock import patch
        from utils.experiment.inputs.batch_stats import distribution

        self.as_test()
        cond = ["C3", "C4", "C5", "C13"]
        self.start(*cond)
        with patch("numpy.random.default_rng", side_effect=AssertionError):
            r = self.batch(cond, self.ref, self.ref)
        body = read(r["batch"]["path"])
        self.assertEqual(len(body["pairs"]), 6)
        self.assertEqual(len(body["audit"]["selections"]), 12)
        self.assertEqual(len(body["audit"]["masks"]), 12)
        self.assertEqual(body["audit"]["slots"]["counts"], [22, 0, 2])
        stats = body["distribution"]
        selections = self.data["selections"]
        for group, results in stats.items():
            prop = []
            for d, item in enumerate(results["rounds"], 1):
                pts = Counter(
                    j
                    for s in selections
                    if s["group"] == group and s["draw"] == d
                    for _, j, _ in s["points"]
                )
                self.assertEqual(item["denominator"], sum(pts.values()))
                self.assertEqual(item["members"], 2)
                self.assertEqual(item["counts"], [pts[j] for j in range(17)])
                prop.append([pts[j] / sum(pts.values()) for j in range(17)])
                self.assertEqual(item["proportions"], prop[-1])
            for a, b in zip(
                results["mean_proportions"], map(mean, zip(*prop)), strict=True
            ):
                self.assertAlmostEqual(a, b)
            if group == "weighted":
                tvd = [sum(abs(x - 1 / 17) for x in p) / 2 for p in prop]
                for a, b in zip(results["rounds"], tvd, strict=True):
                    self.assertAlmostEqual(a["tvd"], b)
                self.assertAlmostEqual(results["tvd_mean"], mean(tvd))
                self.assertAlmostEqual(results["tvd_sample_sd"], stdev(tvd))
            else:
                self.assertEqual(results["reference"], 1 / 17)
                self.assertNotIn("tvd_mean", results)
        selections[-1] = selections[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            distribution([("test", 1, 100), ("test", 1, 200)], cond, selections)

    def test_t24_zero_has_reason_and_no_derived_rate(self):
        self.xy[:] = 0
        self.as_test((100,))
        self.start("C4", "C13")
        r = self.batch(["C4", "C13"], self.ref)
        w = read(r["batch"]["path"])["distribution"]["weighted"]
        self.assertIsNone(w["mean_proportions"])
        self.assertIsNone(w["tvd_mean"])
        for item in w["rounds"]:
            self.assertTrue(item["zero_reason"])
            self.assertEqual(item["denominator"], 0)
            self.assertIsNone(item["proportions"])

    def test_reject_resigned_totals_or_omitted_dependency_and_stale_members(self):
        from utils.io import sha
        from utils.experiment.inputs.build import fingerprint

        self.as_test()
        self.start("C4", "C13")
        original = self.ref

        def resigned(doc):
            ref = self.base / (fingerprint(doc) + ".json")
            save(ref, doc)
            return ref

        edited = read(original)
        edited["dependencies"].pop("protocol")
        self.batch(["C4"], resigned(edited), blocked=True)
        artifact = Path(self.gen["artifact"])
        raw = artifact.read_bytes()
        tampered = read(artifact)
        tampered["totals"] = []
        save(artifact, tampered)
        self.batch(
            ["C4", "C13"], resigned(dict(self.gen, sha256=sha(artifact))), blocked=True
        )
        artifact.write_bytes(raw)
        result = self.batch(["C4", "C13"], original)
        sealed = Path(result["batch"]["path"])
        content = sealed.read_bytes()
        rows = read(sealed)
        rows["inputs"][0] = rows["inputs"][1]
        save(sealed, rows)
        self.batch(["C4", "C13"], original, blocked=True)
        self.assertEqual(read(sealed), rows)
        sealed.write_bytes(content)
        self.assertTrue(self.batch(["C4", "C13"], original)["revalidated"])

    def test_all_scopes_cache_failure_and_independent_uniform_reuse(self):
        self.as_test((100,))
        self.start("C0", "C1", "C2", "C15", stage="--missing-manifests")
        clean = self.ref
        self.start("C14", stage="--missing-manifests")
        window = self.ref
        rows = self.start(*[f"C{i}" for i in range(3, 14)])
        for names, count in [
            (["local"], 40),
            (["local", "C13"], 43),
            (["local", "C13", "C15"], 46),
        ]:
            report = self.batch(names, clean, window, self.ref)
            self.assertEqual(report["actual"]["records"], count)
        obj = self.root / rows[0]["observable"]
        original = obj.read_bytes()
        obj.write_bytes(b"invalid")
        self.batch(["local", "C13", "C15"], clean, window, self.ref, blocked=True)
        obj.write_bytes(original)
        self.assertTrue(
            self.batch(["local", "C13", "C15"], clean, window, self.ref)["revalidated"]
        )
        (self.base / "weights.json").unlink()
        self.batch(["C4"], self.ref, blocked=True)
        self.assertEqual(self.batch(["C13"], self.ref)["actual"]["records"], 3)

    def test_evidence_is_indexed_only_and_never_enables_formal(self):
        from utils.io import sha
        import yaml

        self.as_test((100,))
        self.start("C1", stage="--missing-manifests")
        log = self.base / "commands.log"
        log.write_text("T01 Run accepted")
        index = self.base / "index.json"
        entry = dict(
            case="T01",
            scope="synthetic-Verify",
            path=log.name,
            sha256=sha(log),
            locator="T01 Run",
        )
        save(index, dict(items=[entry]))
        r = self.batch(["C1"], self.ref, evidence=index.name)
        self.assertEqual(r["evidence"]["cases"]["T01"]["state"], "indexed")
        self.assertEqual(r["evidence"]["cases"]["A14"]["state"], "not_run")
        self.assertEqual(r["gates"]["real_b2"], "not_applicable")
        self.assertFalse(r["gates"]["formal_allowed"])
        self.assertEqual(r["checks"]["independent_replay"], 3)
        self.assertEqual(len(r["upstream"]), 1)
        log.write_text("T01 altered")
        self.batch(["C1"], self.ref, evidence=index.name, blocked=True)
        save(index, dict(items=[dict(entry, sha256=sha(log))]))
        self.batch(["C1"], self.ref, evidence=index.name, blocked=True)
        for mode in ("Formal", "Debug"):
            cfg = yaml.safe_load(self.cfg.read_bytes())
            cfg["p0"]["mode"] = mode
            self.cfg.write_text(yaml.safe_dump(cfg))
            self.batch(["C1"], self.ref, blocked=True)

    def test_synthetic_weighted_does_not_verify_real_b2(self):
        self.as_test((100,))
        self.start("C4", "C13")
        for names, state in [
            (["C4", "C13"], "not_verified"),
            (["C13"], "not_applicable"),
        ]:
            r = self.batch(names, self.ref)
            self.assertEqual(r["gates"]["real_b2"], state)
            self.assertFalse(r["gates"]["formal_allowed"])
            self.assertEqual(r["checks"]["paired"], 3 if "C4" in names else None)
            self.assertEqual(r["evidence"]["cases"]["T24"]["state"], "verified")
            self.assertIsNone(r["gates"]["formal_records"])

    def test_pending_rows_do_not_count_or_block_an_independent_request(self):
        self.as_test((100,))
        self.start("C1", "C4", stage="--missing-manifests")
        mixed = self.ref
        self.assertEqual(self.batch(["C1"], mixed)["actual"]["records"], 3)
        r = self.batch(["C1", "C4"], mixed, blocked=True)
        self.assertIn("C4", r["failure"])
        self.start("C4")
        self.assertEqual(
            self.batch(["C1", "C4"], mixed, self.ref)["actual"]["records"], 6
        )

    def test_protocol_registry_damage_blocks_batch_reuse_and_recovery(self):
        self.as_test((100,))
        self.start("C4")
        for folder in ("directions", "offsets", "missing"):
            (path,) = (self.root / f"Verify/{folder}/protocols").glob("*.json")
            raw = path.read_bytes()
            save(path, {})
            self.batch(["C4"], self.ref, blocked=True)
            self.rejected("protocol", "--reuse")
            with self.assertRaises(SystemExit), redirect_stdout(StringIO()) as out:
                main(["--experiment", str(self.cfg), "--recover", str(self.ref)])
            blocked = read(out.getvalue().strip())
            self.assertEqual(blocked["state"], "blocked")
            self.assertFalse(blocked["reused"])
            self.assertEqual(read(path), {})
            path.write_bytes(raw)
            self.assertTrue(self.batch(["C4"], self.ref)["ok"])

    def test_fixture_only_binds_requested_files_but_validates_video_split(self):
        import shutil
        from tests.test_raw_audit import RawFixture
        from utils.io import sha

        raw = RawFixture()
        raw.setUp()
        self.addCleanup(raw.doCleanups)
        for folder in ("joints", "volleyball_ball_annotation", "videos"):
            shutil.copytree(raw.raw / folder / "1", raw.raw / folder / "2")
        raw.sources.update(
            raw_root=str(raw.raw),
            roster=dict(validation=["1-100"], test=["2-100"]),
            hashes={
                str(p.relative_to(raw.raw)): sha(p)
                for p in raw.raw.rglob("*")
                if p.is_file()
            },
        )
        path = self.base / "sources.json"
        save(path, raw.sources)
        del self.options["observations"]
        self.options["fixture"] = path.name
        self.start("C4")
        change = read(path)
        change["hashes"]["volleyball_ball_annotation/2/100.txt"] = "0" * 64
        save(path, change)
        self.assertTrue(self.batch(["C4"], self.ref)["ok"])
        self.assertEqual(read(self.call("--recover", self.ref))["state"], "reused")
        change["hashes"]["volleyball_ball_annotation/1/100.txt"] = "0" * 64
        save(path, change)
        self.batch(["C4"], self.ref, blocked=True)
        raw.sources["roster"]["test"] = ["1-200"]
        save(path, raw.sources)
        self.batch(["C4"], self.ref, blocked=True)

    def test_gate_reports_requested_dependencies_and_missing_full_replay(self):
        self.as_test()
        self.start("C13")
        planned = self.batch(["C13"], plan=True)
        self.assertIn("replay", planned["gates"]["verify_gaps"])
        self.assertNotIn("B2-freeze", planned["gates"]["formal_gaps"])
        actual = self.batch(["C13"], self.ref)
        self.assertEqual(actual["gates"]["verify_gaps"], [])
        self.assertIn("T24", actual["gates"]["required_cases"])
        self.assertIn("formal_replay", actual["gates"]["formal_gaps"])
        self.start("C4")
        absent = self.batch(["C4", "C13"], self.ref, blocked=True)
        self.assertIn("B2-freeze", absent["gates"]["formal_gaps"])
        self.assertIn("C13", absent["gates"]["missing_conditions"])
        self.assertIn("paired", absent["gates"]["verify_gaps"])
        self.assertNotIn("batch", absent)

    def test_reweight_preserves_uniform_batch_identity_and_rejects_old_weighted(self):
        from tests.test_input_recovery import run_recovery
        from utils.io import sha

        self.as_test()
        self.start("C3", "C4", "C5", "C13")
        first = self.batch(["C13"], self.ref)
        path = self.base / "weights.json"
        save(path, dict(version="replacement", weights=[0] + [1 / 16] * 16))
        result = run_recovery(self, self.cfg, [self.ref], approval=sha(path))
        fresh = result["new_generation"]
        self.batch(["C4", "C13"], self.ref, blocked=True)
        self.assertTrue(self.batch(["C4", "C13"], fresh)["ok"])
        path.unlink()
        last = self.batch(["C13"], fresh)
        self.assertEqual(self.batch(["C13"], self.ref)["batch"], first["batch"])
        self.assertNotEqual(first["upstream"], last["upstream"])
        self.assertEqual(last["batch"], first["batch"])
        self.assertTrue(last["revalidated"])

    def test_summary_repair_needs_trusted_pointer_and_all_sources(self):
        self.as_test((100,))
        rows = self.start("C13")
        initial = self.batch(["C13"], self.ref)
        path = Path(initial["batch"]["path"])
        old = path.read_bytes()
        path.write_bytes(b"bad")
        self.batch(["C13"], self.ref, blocked=True)
        fixed = self.batch(["C13"], self.ref, restore=True)
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(Path(fixed["recovery"]["backup"]).read_bytes(), b"bad")
        path.unlink()
        self.assertEqual(
            self.batch(["C13"], self.ref, restore=True)["batch"], initial["batch"]
        )
        path.unlink()
        target = self.root / rows[0]["observable"]
        saved = target.read_bytes()
        target.write_bytes(b"bad")
        self.batch(["C13"], self.ref, restore=True, blocked=True)
        self.assertFalse(path.exists())
        target.write_bytes(saved)
        save(path.with_suffix(".ref"), {})
        self.batch(["C13"], self.ref, restore=True, blocked=True)
        self.assertFalse(path.exists())

    def test_scan_after_blocked_row_and_receipt(self):
        self.as_test()
        rows = self.start("C1", stage="--missing-manifests")
        first = self.ref
        self.start("C13")
        (self.root / rows[0]["observable"]).write_bytes(b"broken")
        r = self.batch(["C1", "C13"], first, self.ref, blocked=True)
        self.assertEqual(r["gates"]["missing_conditions"], ["C1"])
        self.assertEqual(len(r["scan"]["checked"]), 11)
        self.assertEqual(len(r["scan"]["blocked"]), 1)
        self.assertNotIn("batch", r)
        first.write_bytes(b"{}")
        r = self.batch(["C1", "C13"], first, self.ref, blocked=True)
        self.assertEqual(len(r["scan"]["checked"]), 6)
        self.assertEqual(len(r["scan"]["not_checked"]), 6)
        self.assertEqual(r["gates"]["missing_conditions"], ["C1"])

    def test_c0_supplement_uses_independent_special_protocol_and_checks_later_rows(
        self,
    ):
        self.start("C14", stage="--check-c14")
        special = self.ref
        save(self.base / "clean.json", dict(version="independent-clean"))
        self.options["protocol"] = "clean.json"
        self.start("C0", stage="--missing-manifests")
        before = self.batch(["C0"], self.ref)
        attached = self.batch(["C0"], self.ref, special=str(special))
        self.assertEqual(before["batch"], attached["batch"])
        self.assertEqual(attached["special"]["records"], 3)
        r = self.batch(["C0"], self.base / "broken", special=str(special), blocked=True)
        self.assertEqual(r["special"]["records"], 3)

    def test_resigned_generation_metadata_rejected(self):
        from utils.experiment.inputs.build import fingerprint

        self.as_test((100,))
        self.start("C13")
        for key in ("command", "run_id", "config_sha256", "dependencies"):
            gen = read(self.ref)
            if key == "dependencies":
                gen[key]["observations"] = "0" * 64
            else:
                gen.pop(key)
            path = self.base / (fingerprint(gen) + ".json")
            save(path, gen)
            self.batch(["C13"], path, blocked=True)

    def test_matrix_and_limits_must_match_registered_protocol(self):
        from unittest.mock import patch

        self.start("C0", stage="--missing-manifests")
        r = self.batch(["C0"], self.ref)
        self.assertEqual(len(r["plan"]["matrix_sha256"]), 64)
        with patch("utils.experiment.inputs.directions.LIMIT", 31):
            self.batch(["C0"], self.ref, blocked=True)

    def test_registered_verify_rejects_weighted_or_fixture_dependency_before_loading(
        self,
    ):
        import yaml
        from unittest.mock import patch

        self.as_test((100,))
        self.start("C13")
        cfg = yaml.safe_load(self.cfg.read_bytes())
        del cfg["p0"]["observations"]
        cfg["p0"]["conditions"] = ["C4"]
        self.cfg.write_text(yaml.safe_dump(cfg))
        with patch(
            "utils.readers.volleyball_audit.VolleyballSource.__init__",
            side_effect=AssertionError,
        ):
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                self.call("--offset-inputs")
            self.assertIn("B2", err.getvalue())
            r = self.batch(["C4"], self.ref, blocked=True)
        self.assertEqual(r["scope"], "registered-Verify")
        self.assertEqual(r["request"], read(self.base / "request.json"))
        self.assertEqual(r["config_sha256"], sha(self.cfg))
        self.assertEqual(r["request_sha256"], sha(self.base / "request.json"))
        self.assertEqual(r["gates"]["real_b2"], "not_provided")
        self.assertIn("B2-decision", r["gates"]["formal_gaps"])
        self.assertFalse(r["gates"]["formal_allowed"])
        self.assertEqual(r["gates"]["real_raw"], "not_run")
        self.assertIsNone(r["actual"])
        self.assertNotIn("batch", r)

    def test_batch_cli_preserves_failed_preflight_without_shared_access(self):
        from unittest.mock import patch

        request = self.base / "request.json"
        save(request, {"experiments": ["C0"], "receipts": ["unreadable.json"]})
        with patch(
            "utils.experiment.inputs.batch.configuration", side_effect=AssertionError
        ):
            for bad in ("p0: [", "schema: atsr.experiment.v2", "p0: [bad]"):
                self.cfg.write_text(bad)
                for action in ("plan", "verify", "restore"):
                    with self.subTest(action=action, bad=bad):
                        argv = [
                            "atsr-inputs",
                            "--experiment",
                            str(self.cfg),
                            f"--{action}-batch",
                            str(request),
                        ]
                        with (
                            patch("sys.argv", argv),
                            redirect_stdout(StringIO()) as out,
                            redirect_stderr(StringIO()),
                            self.assertRaises(SystemExit) as err,
                        ):
                            main()
                        self.assertEqual(err.exception.code, 2)
                        row = read(out.getvalue().strip())
                        self.assertEqual(row["command"], argv)
                        self.assertEqual(row["operation"], action)
                        self.assertEqual(row["state"], "blocked")
                        self.assertFalse(row["ok"])
                        self.assertEqual(row["scope"], "unverified")
                        self.assertIsNone(row["actual"])
                        self.assertTrue(row["first_difference"])
                        self.assertEqual(row["request"], read(request))
                        self.assertEqual(row["config_sha256"], sha(self.cfg))
                        self.assertEqual(row["request_sha256"], sha(request))
                        self.assertNotIn("batch", row)
        self.assertEqual(
            len(list((self.base / "workdir/inputs/batch").glob("*/*.json"))), 9
        )
        self.assertFalse(self.root.exists())

    def test_non_json_config_blocks_before_verification_and_publication(self):
        self.start("C0", stage="--missing-manifests")
        cfg = self.cfg.read_text()
        for name in ("2026-12-19", ".nan", "{1: bad, key: value}", "!!binary YQ=="):
            with self.subTest(name=name):
                self.cfg.write_text(cfg + f"\nname: {name}\n")
                row = self.batch(["C0"], self.ref, blocked=True)
                self.assertEqual(row["state"], "blocked")
                self.assertIn("JSON", row["first_difference"])
                self.assertEqual(row["config_sha256"], sha(self.cfg))
                self.assertEqual(row["scope"], "unverified")
                self.assertIsNone(row["actual"])
                self.assertTrue(row.keys().isdisjoint({"config", "batch", "upstream"}))
                self.assertFalse((self.root / "Verify/batches").exists())
        self.cfg.write_text(cfg + '\nname: "2026-12-19"\n')
        self.assertEqual(self.batch(["C0"], self.ref)["state"], "verified")

    def test_batch_cli_checks_under_the_shared_lock(self):
        from filelock import FileLock, Timeout
        from unittest.mock import patch
        from utils.experiment.inputs.batch import configuration

        self.start("C0", stage="--missing-manifests")
        lock = FileLock(self.root / "Verify/recovery.lock", timeout=0)

        def guarded(*args):
            with self.assertRaises(Timeout):
                with lock:
                    self.fail("batch checked without the shared lock")
            return configuration(*args)

        with patch(
            "utils.experiment.inputs.batch.configuration", side_effect=guarded
        ) as checked:
            self.batch(["C0"], self.ref, plan=True)
            self.batch(["C0"], self.ref)
            self.batch(["C0"], self.ref, restore=True)
            self.assertEqual(checked.call_count, 3)
        with lock:
            self.assertTrue(lock.is_locked)

    def test_failed_configuration_never_invents_a_source(self):
        import yaml

        self.start("C0", stage="--missing-manifests")
        cfg = yaml.safe_load(self.cfg.read_bytes())
        for changes, expected in [
            ({"unexpected": "override"}, "synthetic-Verify"),
            ({"fixture": "also-raw.json"}, "unverified"),
        ]:
            self.cfg.write_text(yaml.safe_dump(dict(cfg, p0={**cfg["p0"], **changes})))
            result = self.batch(["C0"], self.ref, blocked=True)
            self.assertEqual(result["scope"], expected)
        # 配置能进入批次入口，但登记的名册和数据集信息均不足。
        self.cfg.write_text(
            yaml.safe_dump(
                {
                    "project_root": cfg["project_root"],
                    "p0": {"mode": "Verify", "artifacts": str(self.root)},
                }
            )
        )
        r = self.batch(["C0"], self.ref, blocked=True)
        self.assertEqual(r["scope"], "unverified")
        self.assertEqual(r["request"]["experiments"], ["C0"])
        self.assertEqual(r["config_sha256"], sha(self.cfg))
        self.assertEqual(r["request_sha256"], sha(self.base / "request.json"))

    def test_registered_route_with_mock_inventory_no_real_data(self):
        """仅在临时目录用一片段替身检查分路。不会读取或登记真实原包。"""
        from unittest.mock import patch
        from tests.test_raw_audit import RawFixture
        from utils.experiment.inputs.batch import matrix_config
        from utils.io import sha

        raw = RawFixture()
        raw.setUp()
        self.addCleanup(raw.doCleanups)
        raw.sources.update(
            roster={"test": ["1-100"]},
            hashes={
                str(p.relative_to(raw.raw)): sha(p)
                for p in raw.raw.rglob("*")
                if p.is_file()
            },
        )

        def mock_inventory(*args):
            return raw.raw.resolve(), raw.sources, False

        def size(root, adapter):
            return dict(matrix_config(root, adapter), target={"test": 1})

        del self.options["observations"]
        self.options["splits"] = ["test"]
        with (
            patch("utils.readers.volleyball_audit.registration", mock_inventory),
            patch.dict("utils.readers.volleyball_inventory.EXPECTED", {"test": (1, 1)}),
            patch("utils.experiment.inputs.batch.matrix_config", size),
        ):
            self.start("C0", "C1", "C2", "C15", stage="--missing-manifests")
            masks = self.ref
            self.start("C14", stage="--missing-manifests")
            whole = self.ref
            self.start("C13")
            self.assertEqual(len(self.replay()[1]["inputs"]), 3)
            self.assertEqual(len(self.replay("--reuse")[1]["inputs"]), 3)
            r = self.batch(
                ["C0", "C1", "C2", "C13", "C14", "C15"], masks, whole, self.ref
            )
            self.assertEqual(r["actual"]["records"], 16)
            self.assertEqual(r["scope"], "registered-Verify")
            self.assertFalse(r["formal"])
            self.rejected("read-only", "--regenerate")
