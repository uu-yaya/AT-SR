"""逐组件日志按正式处理顺序使用源帧与人物槽，不改变计算结果。"""

from argparse import ArgumentParser, Namespace
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from rich.console import Console

from atsr.pipeline import repair_window
from atsr.terminal import add_options, current, terminal
from tests.test_pipeline import skeleton


class TerminalFlowTests(TestCase):
    def test_decisions_use_source_indices_and_same_coordinates(self):
        raw = skeleton()
        raw[10, 0, 9] += [2000, 0]
        raw[11, 0, 9] = 0
        expected = repair_window(raw)
        stream = StringIO()
        with terminal(
            Namespace(quiet=False, log_points=None), console=Console(file=stream, width=150)
        ) as trace:
            trace.window("片段", np.arange(20) + 507, np.array([31]))
            result = repair_window(raw)
        output = stream.getvalue()
        self.assertLess(output.index("PAD"), output.index("SOR"))
        self.assertLess(output.index("SOR"), output.index("OFMR"))
        self.assertIn("源帧 517 · 槽 31 · 左腕", output)
        self.assertIn("端点 517 / 519", output)
        self.assertIn("(2127.00, 196.00) → (127.00, 196.00)", output)
        np.testing.assert_array_equal(result.coordinates, expected.coordinates)
        self.assertIsNone(current.get())

    def test_failure_only_logs_steps_already_completed(self):
        stream = StringIO()
        with (
            terminal(Namespace(quiet=False, log_points=0), console=Console(file=stream)),
            patch("atsr.pipeline.offset_candidates", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            repair_window(skeleton())
        output = stream.getvalue()
        self.assertIn("PAD", output)
        self.assertNotIn("SOR", output)
        self.assertNotIn("OFMR", output)

    def test_quiet_and_all_options(self):
        parser = ArgumentParser()
        add_options(parser)
        self.assertIsNone(parser.parse_args(["--log-points", "all"]).log_points)
        self.assertEqual(parser.parse_args([]).log_points, 2)
        stream = StringIO()
        with terminal(parser.parse_args(["--quiet"]), console=Console(file=stream)):
            repair_window(skeleton())
        self.assertEqual(stream.getvalue(), "")
