"""F03 补充。回放时按原批次位置读取 C13，任何加权访问均触发测试失败。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from utils.experiment import preflight_pairs as pairs
from utils.experiment.preflight import digest
from utils.experiment.preflight_sources import synthetic_view


class Guard:
    def __init__(self, source, allowed):
        self.source = source
        self.allowed = allowed

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        if key not in self.allowed:
            raise AssertionError(f"Forbidden weighted access {key}")
        return self.source[key]

    def __iter__(self):
        raise AssertionError("Unexpected scan")


class UniformProjection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.view = synthetic_view("prepare", "test")
        cls.req = pairs.pair_request("test", ["C13", "C4"], draws=[3, 1], sample_size=2)
        cls.b2 = pairs.synthetic_b2()
        cls.bundle, cls.pin, cls.c13 = pairs.prepare_projectable_pairs(
            cls.view, cls.req, cls.b2
        )

    @classmethod
    def tearDownClass(cls):
        del cls.view, cls.bundle

    def test_read_only_c13_and_shared_masks(self):
        subset = pairs.pair_request("test", ["C13"], draws=[1, 3], sample_size=2)
        single, pin = pairs.prepare_pairs(self.view, subset)
        expected = pairs.replay_pairs(self.view, subset, single, pin)
        good = self.bundle
        slots = [2, 3, 6, 7]
        original = good["manifest"]
        rows = [original["rows"][i] for i in slots]
        records = original["records"]
        permitted = {
            k: Guard(records[k], {r[k] for r in rows})
            for k in ("off_id", "direction_id")
        }
        permitted["miss_id"] = Guard(
            records["miss_id"], {v for r in rows for v in r["screening"]}
        )
        manifest = Guard(
            dict(original, rows=Guard(original["rows"], slots), records=permitted),
            {"request", "binding", "rows", "records"},
        )
        bundle = dict(
            manifest=manifest,
            observable=Guard(good["observable"], slots),
            evaluation=Guard(good["evaluation"], slots),
        )
        with (
            patch.object(pairs, "validate_b2", side_effect=AssertionError),
            patch.object(pairs, "prepare_pairs", side_effect=AssertionError),
            patch.object(pairs, "seal_projection", side_effect=AssertionError),
            patch("numpy.random.Generator", side_effect=AssertionError),
        ):
            current = pairs.replay_projection(
                self.view, self.req, bundle, self.pin, self.c13
            )
        self.assertEqual(len(current["rows"]), 4)
        for actual, want in zip(current["rows"], expected["rows"], strict=True):
            self.assertEqual(actual.keys(), want.keys())
            for key in want:
                np.testing.assert_array_equal(actual[key], want[key])

    def test_verify_existing_batch_before_sealing(self):
        self.assertEqual(digest(self.bundle["manifest"]), self.pin)
        self.assertEqual(
            pairs.seal_projection(self.view, self.req, self.bundle, self.pin, self.b2),
            self.c13,
        )
        damaged = deepcopy(self.bundle)
        damaged["observable"][0]["xy"].flat[0] += 1
        with self.assertRaisesRegex(ValueError, "observable"):
            pairs.seal_projection(self.view, self.req, damaged, self.pin, self.b2)
        # 既有合法投影仍可验 C13，本次并未核准受损的 C4。
        self.assertEqual(
            len(
                pairs.replay_projection(
                    self.view, self.req, damaged, self.pin, self.c13
                )["rows"]
            ),
            4,
        )
        with self.assertRaisesRegex(ValueError, "B2"):
            pairs.seal_projection(self.view, self.req, self.bundle, self.pin, None)

    def test_binding_permission_and_order(self):
        with self.assertRaisesRegex(ValueError, "only permits"):
            pairs.replay_projection(None, None, None, None, None, condition="C4")
        for pin, c13 in ((self.pin, None), ("0" * 64, self.c13), (self.pin, self.pin)):
            with self.assertRaisesRegex(ValueError, "pin"):
                pairs.replay_projection(self.view, self.req, self.bundle, pin, c13)
        with self.assertRaisesRegex(ValueError, "protocol"):
            pairs.replay_projection(
                self.view,
                self.req | {"protocol": "old"},
                self.bundle,
                self.pin,
                self.c13,
            )
        for i in (0, 3, 6):
            damaged = deepcopy(self.bundle)
            rows = damaged["manifest"]["rows"]
            rows[2], rows[i] = rows[i], rows[2]
            with self.assertRaisesRegex(ValueError, "C13"):
                pairs.replay_projection(
                    self.view, self.req, damaged, self.pin, self.c13
                )

    def test_protect_real_rows_and_dereferences(self):
        for layer, field in (("observable", "xy"), ("evaluation", "offset")):
            damaged = deepcopy(self.bundle)
            values = damaged[layer][7][field]
            values.flat[0] = not values.flat[0]
            with self.assertRaisesRegex(ValueError, layer):
                pairs.replay_projection(
                    self.view, self.req, damaged, self.pin, self.c13
                )
        damaged = deepcopy(self.bundle)
        m = damaged["manifest"]
        r = m["rows"][2]
        m["records"]["off_id"][r["off_id"]]["points"].reverse()
        with self.assertRaisesRegex(ValueError, "damaged manifest"):
            pairs.replay_projection(self.view, self.req, damaged, self.pin, self.c13)
        # 假冒 C13 指向加权记录时，在解引用前阻断。
        r["off_id"] = m["rows"][0]["off_id"]
        m["records"] = Guard({}, set())
        with self.assertRaisesRegex(ValueError, "C13 pin"):
            pairs.replay_projection(self.view, self.req, damaged, self.pin, self.c13)
