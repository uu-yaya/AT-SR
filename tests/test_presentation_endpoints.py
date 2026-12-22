"""图 18 的独立手算反例。仅在内存中构造按帧观测，不运行模型或任何修复步骤。"""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utils.experiment import presentation as view, recognition_contract as rc
from utils.experiment.scoring import presentation_endpoints as ep
from utils.experiment.scoring import presentation_endpoint_plot as plot


class FourCells(unittest.TestCase):
    def test_five_clips(self):
        panel, state = ep.four_cells(
            [0, 0, 0, 0, 1], [1] * 5, [0, 0, 1, 1, 1], [0, 1, 0, 2, 0], [0] * 5
        )
        self.assertEqual(state["codes"], ["101", "100", "101", "100", "001"])
        self.assertEqual(panel["matrix"], [[1, 1], [1, 1]])
        self.assertEqual(panel["cells"], [[[0], [1]], [[2], [3]]])
        self.assertEqual((panel["pf"], panel["nf"]), (1, 1))
        self.assertEqual((panel["all"]["pf"], panel["all"]["nf"]), (2, 1))
        self.assertEqual((panel["all"]["changed"], panel["all"]["wrong_to_wrong"]), (4, 1))
        self.assertEqual(panel["all"]["pp"], 20)

    def test_empty_and_wrong_to_different_wrong(self):
        panel, _ = ep.four_cells([0, 1], [0, 1], [0, 1], [0, 1], [0, 0])
        self.assertEqual(panel["matrix"], [[0, 0], [0, 0]])
        self.assertEqual(panel["members"], [])
        panel, _ = ep.four_cells([0], [2], [1], [3], [0])
        self.assertEqual(panel["cells"][1][1], [0])
        self.assertEqual((panel["all"]["wrong_to_wrong"], panel["pf"], panel["nf"]), (1, 0, 0))

    def test_no_substitution_for_missing_clean_or_raw(self):
        for inputs in [(None, [1]), ([0], None), ([0], [])]:
            with self.assertRaises(ValueError):
                ep.four_cells(*inputs, [0], [0], [0])
        joint = dict(source=dict(entry=ep.archive.MATRIX))
        for pieces in (rc.expand(["62"]), rc.expand(["18b/C5"])):
            with self.assertRaisesRegex(ValueError, "仅表 62"):
                ep.rebuild({}, dict(joint, pieces=pieces), Path("."))


def fixture():
    obs = np.array([True, False, True, False, True])[:, None, None]
    xy = np.array([[4.0, 2.0], [0.0, 0.0], [6.0, 2.0], [0.0, 0.0], [8.0, 2.0]])[:, None, None, :]
    off = np.array([[5.0, 2.0], [0.0, 0.0], [5.0, 2.0], [0.0, 0.0], [11.0, 2.0]])[:, None, None, :]
    raw = {k: np.array(0) for k in ep.archive.OBSERVABLE}
    raw.update(observed=obs, xy=xy, occupied=np.array([True]))
    original = deepcopy(raw)
    original["observed"][3] = True
    values = []
    for method, source, second in [("M-A", xy, 7), ("M-B", off, 8)]:
        coords = off.copy()
        coords[1, 0, 0] = [5.0, 2.0]
        coords[3, 0, 0] = [second, 2.0]
        values.append(
            dict(
                raw,
                trace_xoff=off.copy(),
                fill_scheme=np.array(method),
                fill_endpoints=np.array([[0, 2], [2, 4]]),
                fill_idx=np.array([[0, 1, 0, 0], [0, 3, 0, 0]], dtype=np.int16),
                fill_endpoint_xy=source[[[0, 2], [2, 4]], 0, 0],
                fill_weights=np.full((2, 2), 0.5),
                fill_coordinates=coords,
                fill_written=np.ones(2, dtype=bool),
                fill_write=~obs,
                fill_post_valid=np.ones_like(obs),
            )
        )
    return original, raw, *values


class PointIdentity(unittest.TestCase):
    def test_reused_endpoint_native_missing_and_cancellation(self):
        out, meta = ep.trace(*fixture(), "test")
        self.assertEqual(
            out["counts"], dict(endpoints=3, missing=2, modified_endpoints=3, used=2, changed=1)
        )
        self.assertEqual(out["endpoints"][1]["links"], [0, 1])
        self.assertEqual([r["native"] for r in out["missing"]], [True, False])
        self.assertEqual([r["cancelled"] for r in meta], [True, False])
        self.assertEqual(meta[0]["coordinate_delta"], [0.0, 0.0])

    def test_same_count_wrong_point_weight_coordinate_or_scheme(self):
        for key, loc, wrong in [
            ("fill_idx", (1, 1), 1),
            ("fill_endpoints", (0, 1), 4),
            ("fill_weights", (0, 0), 0.4),
            ("fill_endpoint_xy", (0, 0, 0), 7.0),
            ("fill_written", 0, False),
            ("fill_coordinates", (1, 0, 0, 0), 6.0),
            ("fill_scheme", (), "M-A"),
        ]:
            data = fixture()
            data[-1][key][loc] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                ep.trace(*data, "test")
        for key in ("fill_weights", "fill_endpoints"):
            data = fixture()
            for item in data[2:]:
                item[key][0] = [1, 0]
            with self.assertRaises(ValueError):
                ep.trace(*data, "test")

    def test_one_or_neither_side_and_empty_slot(self):
        obs = np.zeros((3, 3, 1), dtype=bool)
        obs[1, 0, 0] = True
        points, ends, weights = ep.geometry(obs, np.array([True, True, False]))
        self.assertEqual(points.tolist(), [[0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]])
        self.assertEqual(ends.tolist(), [[-1, 1], [-1, -1], [-1, -1], [1, -1], [-1, -1]])
        self.assertEqual(weights.tolist(), [[0, 1], [0, 0], [0, 0], [1, 0], [0, 0]])


class Presentation(unittest.TestCase):
    def test_visible_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plot.svg"
            path.write_text(
                '<svg viewBox="0 0 147 112"><g id="read"><text x="5" y="12">1</text></g></svg>'
            )
            plot.validate_svg(path, dict(read=dict(x=5, y=11, text="1")))
            for record in (dict(x=6, y=11, text="1"), dict(x=5, y=11, text="0")):
                with self.assertRaisesRegex(ValueError, "读数"):
                    plot.validate_svg(path, dict(read=record))

    def test_other_source_is_missing_only_in_batch(self):
        view.check_stage("offset-endpoints", view.JOIN)
        view.check_stage("fill-modified", "atsr.ofmr.D11.v1")
        for uid, schema in [
            ("fill-overall", view.JOIN),
            (ep.QUERY, "atsr.ofmr.D11.v1"),
            ("residual-error", "atsr.mpgcn.verify.v1"),
        ]:
            with self.assertRaises(FileNotFoundError):
                view.check_stage(uid, schema)
        self.assertIn("scoring/presentation_endpoint_plot", view.dependencies(ep.QUERY))
        self.assertNotIn("scoring/recognition", view.dependencies("fill-modified"))
