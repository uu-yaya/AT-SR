"""P0 有序选点。合成夹具与固定随机输入均走输入准备的实际选点路径。"""

from fractions import Fraction
from unittest.mock import patch

import numpy as np

from tests.test_missing_manifests import MaskFixture
from utils.io import read, save


class OffsetManifests(MaskFixture):
    def setUp(self):
        super().setUp()
        self.xy[:, :, 11:13, 1] += 5
        self.register()
        self.weights = self.base / "weights.json"
        save(self.weights, dict(version="synthetic-a", weights=[1 / 17] * 17))

    def generate(self, *conditions, **kw):
        return self.prepare(*conditions, stage="--offset-manifests", fixture_weights="weights.json", **kw)

    def test_t01_paired_screening_and_c13_weight_isolation(self):
        first = self.generate("C4")
        self.assertEqual(len(first["selections"]), 3)
        combined = self.generate("C5", "C6", "C4", "C13")
        weighted = [s for s in combined["selections"] if s["group"] == "weighted"]
        self.assertEqual(weighted, first["selections"])
        self.assertEqual(len(combined["inputs"]), 12)
        self.weights.unlink()
        uniform = self.generate("C13")
        self.assertNotIn("weight", str(uniform))
        self.assertEqual(uniform, self.generate("C13", operation="resume"))
        self.assertEqual(
            uniform["selections"], [s for s in combined["selections"] if s["group"] == "uniform"]
        )
        for w, u in zip(weighted, uniform["selections"]):
            self.assertEqual(w["screening"], u["screening"])
            self.assertEqual(w["pool"], u["pool"])
            self.assertEqual((w["e"], w["N"], len(w["points"])), (3264, 163, 163))
            self.assertEqual(u["actual_rate"], 163 / 3264)
            self.assertEqual(len(w["screening"]), 2)
            self.assertEqual(len(set(map(tuple, u["points"]))), 163)

    def fixed(self, e, points, group="weighted", rngs=None, *, weights=None, failed=False, overlap=False):
        self.xy[:] = 0
        self.xy[0, :, [5, 6], :] = [1, 1]
        self.xy[0, :, [11, 12], :] = [1, 6]
        candidates = list(map(tuple, points))
        candidates.extend(p for p in np.ndindex((12, 17, 20)) if 2 <= p[2] <= 17 and p not in points)
        candidates = candidates[:e]
        for m, j, t in candidates:
            self.xy[t, m, j] = [2, 3]
        self.register()
        self.weights.unlink(missing_ok=True)
        if group == "weighted":
            save(self.weights, dict(version="only-for-probe", weights=weights or [2 / 3, 1 / 3] + [0] * 15))
        removed = candidates[len(points) :]
        data = dict(Rand=removed[::2], **{"Part-5f": removed[1::2] + (removed[:1] if overlap else [])})
        if rngs is not None:
            data["attempts"] = rngs
        save(self.base / "probe.json", data)
        result = self.generate(
            "C4" if group == "weighted" else "C13", selection_probe="probe.json", failed=failed
        )
        self.assertTrue(result["controlled"])
        return result["selections"][0]

    def test_t25_fixed_inputs_use_real_order_and_conditional_probabilities(self):
        a, b, c, d = (0, 0, 6), (0, 1, 5), (0, 1, 6), (0, 1, 8)
        for points, draws, expected, masses in [
            ([a, b, d], [0.49, 0.60, 0.30], [a], [2, 1, 1]),
            ([a, b, d], [0.25, 0.60, 0.30], [b], [2, 1, 1]),
            ([a, b, c, d], [0.49, 0.95, 0.90, 0.60], [b, a], [2, 1, 1, 1]),
            ([a, b, c, d], [0.20, 0.95, 0.90, 0.60], [b, d], [2, 1, 1, 1]),
        ]:
            fixed = [[*p, value] for p, value in zip(points, draws)]
            r = self.fixed(len(expected) * 20, points, rngs=[fixed[::-1]])
            self.assertEqual(r["points"], list(map(list, expected)))
            trace = r["attempts"][0]
            self.assertEqual(trace["order"], r["points"])
            theoretical = [float(Fraction(n, sum(masses))) for n in masses]
            np.testing.assert_allclose(trace["steps"][0]["probabilities"], theoretical)
            if len(points) == 4:
                self.assertEqual(trace["steps"][1]["positions"], [list(a), list(d)])
                np.testing.assert_allclose(trace["steps"][1]["probabilities"], [2 / 3, 1 / 3])
        for points, perm, expected in [([a, b, d], [d, a, b], [d]), ([a, b, c, d], [b, c, d, a], [b, d])]:
            r = self.fixed(len(expected) * 20, points, "uniform", [perm])
            self.assertEqual(r["points"], list(map(list, expected)))
            steps = r["attempts"][0]["steps"]
            self.assertEqual(steps[0]["probabilities"], [1 / len(points)] * len(points))
            if len(points) == 4:
                self.assertEqual(steps[1]["probabilities"], [0.5, 0.5])

    def test_t08_counts_before_mask_union_and_zero_rate(self):
        for n, expected in [(0, 0), (9, 0), (10, 1)]:
            points = [(0, 0, t) for t in range(2, 2 + n)]
            result = self.fixed(n, points, "uniform")
            self.assertEqual((result["N"], result["actual"]), (expected, expected))
            self.assertEqual(result["actual_rate"], expected / n if n else None)
            self.assertEqual(result["attempt_count"], expected)
        full = [(m, j, t) for m, j, t in np.ndindex((12, 17, 20)) if 2 <= t <= 17]
        r = self.fixed(3264, full[:2800], "uniform", overlap=True)
        self.assertEqual((r["N"], r["pool"]["size"], r["actual"]), (163, 2800, 163))
        self.assertGreaterEqual(r["bounds"]["lower"], 934)

    def test_t09_adjacent_positions_are_only_excluded_on_same_track(self):
        points = [(0, 0, 5), (0, 0, 7), (0, 1, 5), (1, 0, 5)]
        r = self.fixed(80, points, "uniform", [points])
        self.assertEqual(r["points"], list(map(list, points)))

    def test_t10_t25c_attempt_conditioning_and_only_success_counts(self):
        a, b, c = (0, 1, 5), (0, 1, 6), (0, 1, 7)
        for group, inputs in [
            ("weighted", [[[*a, 0.3], [*b, 0.9], [*c, 0.6]], [[*a, 0.8], [*b, 0.7], [*c, 0.5]]]),
            ("uniform", [[b, a, c], [a, b, c]]),
        ]:
            r = self.fixed(40, [a, b, c], group, inputs)
            self.assertEqual([r["bounds"][k] for k in ("lower", "upper")], [1, 2])
            self.assertEqual(r["attempt_count"], 2)
            self.assertEqual(r["attempts"][0]["order"], [list(b)])
            self.assertEqual(r["attempts"][0]["conditional"], [1 / 3])
            self.assertEqual(r["points"], [list(a), list(c)])
            self.assertEqual(r["selected_by_joint"][1], 2)

    def test_t11_impossible_never_draws(self):
        for points, shortage in [([], 2), ([(0, 0, 5), (0, 0, 6)], 1)]:
            r = self.fixed(40, points, "uniform", [], failed=True)
            self.assertEqual((r["state"], r["attempt_count"], r["shortage"]), ("impossible", 0, shortage))

    def test_t12_weighted_bound_does_not_limit_uniform(self):
        weights = [0] * 17
        weights[10] = 1
        full = [(m, j, t) for m, j, t in np.ndindex((12, 17, 20)) if 2 <= t <= 17]
        w = self.fixed(3264, full, "weighted", [], weights=weights, failed=True)
        self.assertEqual((w["positive"], w["bounds"]["upper"], w["shortage"]), (192, 96, 67))
        u = self.fixed(3264, full, "uniform")
        self.assertEqual(u["actual"], 163)
        self.assertEqual(u["bounds"]["upper"], 1632)
        self.assertTrue(any(j != 10 for m, j, t in u["points"]))

    def test_t13_512_boundaries_and_guaranteed_shortfall(self):
        a, b, c = (0, 1, 5), (0, 1, 6), (0, 1, 7)
        fail = [b, a, c]
        r = self.fixed(40, [a, b, c], "uniform", [fail] * 511 + [[a, b, c]])
        self.assertEqual(r["attempt_count"], 512)
        self.assertEqual(r["points"], [list(a), list(c)])
        f = self.fixed(40, [a, b, c], "uniform", [fail] * 512, failed=True)
        self.assertEqual((f["state"], f["shortage"], f["max_selected"]), ("attempts_exhausted", 1, 1))
        self.assertEqual(f["points"], [])
        with patch("utils.experiment.inputs.selection.ordered_positions", return_value=[a]):
            g = self.fixed(40, [a, c], "uniform", [[a, c]], failed=True)
        self.assertEqual(g["state"], "inconsistent")
        self.assertEqual(g["attempt_count"], 1)
        self.assertEqual(g["attempts"][0]["remaining"], [list(c)])

    def test_t13_every_possible_16_frame_track(self):
        from utils.experiment.inputs.selection import segment_bounds

        # 枚举所有合法选集。若候选只在选集及相邻位置出现，选集即为极大。
        size = 1 << 16
        lo, hi = [17] * size, [-1] * size
        for chosen in range(size):
            if chosen & (chosen << 1):
                continue
            n = chosen.bit_count()
            adjacent = ((chosen << 1) | (chosen >> 1)) & (size - 1)
            subset = adjacent
            while True:
                mask = chosen | subset
                lo[mask] = min(n, lo[mask])
                hi[mask] = max(n, hi[mask])
                if not subset:
                    break
                subset = (subset - 1) & adjacent
        for bits in range(size):
            track = np.array([bool(bits & (1 << j)) for j in range(16)])
            b = segment_bounds(track[None, None, :])
            self.assertEqual((b["lower"], b["upper"]), (lo[bits], hi[bits]), bits)

    def test_t02_concurrent_batches_resume_and_missing_bindings(self):
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        import sys
        import yaml
        from tests.test_missing_manifests import ROOT

        def run(tag, conditions, op):
            cfg = self.base / (tag + ".yaml")
            cfg.write_text(
                yaml.safe_dump(
                    dict(
                        schema="atsr.experiment.v2",
                        project_root=str(ROOT),
                        dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
                        p0=dict(
                            self.options, conditions=conditions, operation=op, fixture_weights="weights.json"
                        ),
                    )
                )
            )
            command = [
                sys.executable,
                "-m",
                "utils.experiment.inputs.build",
                "--experiment",
                str(cfg),
                "--offset-manifests",
            ]
            receipt = read(subprocess.check_output(command, cwd=ROOT, text=True).strip())
            return read(receipt["artifact"]), receipt["generation"]

        self.register([200, 100])
        with ThreadPoolExecutor(2) as executor:
            one = executor.submit(run, "a", ["C4", "C13"], "regenerate")
            two = executor.submit(run, "b", ["C13", "C4"], "regenerate")
            first = one.result()[0]
            self.assertEqual(first, two.result()[0])
        self.register([100])
        part, counts = run("c", ["C4", "C13"], "resume")
        self.assertEqual(counts["selections_reused"], 6)
        self.assertEqual(part["selections"], [s for s in first["selections"] if s["anchor"] == 100])
        self.register([100, 200])
        binding = next((self.base / "shared/Verify/offsets/bindings").glob("*.json"))
        binding.unlink()
        resumed, counts = run("d", ["C4", "C13"], "resume")
        self.assertEqual(resumed, first)
        self.assertEqual((counts["selections_reused"], counts["selections_generated"]), (11, 1))

    def test_changed_weight_does_not_invalidate_uniform_or_count_failed_attempts(self):
        base = self.generate("C13")
        combined = self.generate("C4", "C13", "C3")
        self.assertEqual(len(combined["totals"]), 6)
        save(self.weights, dict(version="mono", weights=[1] + [0] * 16))
        run = self.generate("C4", "C13", operation="resume", failed=True)
        self.assertEqual(base["selections"], [s for s in run["selections"] if s["group"] == "uniform"])
        for t in run["totals"]:
            if t["group"] == "weighted":
                self.assertFalse(t["complete"])
                self.assertEqual(sum(t["selected_by_joint"]), 0)
                self.assertIsNone(t["proportions"])
            else:
                self.assertTrue(t["complete"])
                self.assertEqual(sum(t["selected_by_joint"]), 163)

    def test_t02_changed_selection_generator_blocks_mixed_resume(self):
        self.generate("C4")
        (version,) = (self.base / "shared/Verify/offsets/protocols").glob("*.json")
        data = read(version)
        data["selection.py"] = "older implementation"
        save(version, data)
        for operation in ("resume", "regenerate"):
            with self.assertRaises(SystemExit):
                self.generate("C4", operation=operation)
