import os
import subprocess
import sys
import unittest

import numpy as np

from utils.experiment.scoring.recognition import measures


class SharedEvaluationTests(unittest.TestCase):
    def test_import_without_f1_or_run_directory(self):
        env = os.environ.copy()
        env.pop("ATSR_EVAL_RUN", None)
        probe = (
            "import sys\n"
            "from utils import io\n"
            "from utils.experiment.inputs.missing import generate_mask\nfrom utils.experiment.inputs.offset import ordered_positions\n"
            "assert 'experiments.f1' not in sys.modules\n"
        )
        subprocess.run([sys.executable, "-c", probe], env=env, check=True)

    def test_confusion_uses_the_experiments_class_count(self):
        summary, matrix = measures([0, 1, 2, 2], [0, 2, 2, 2], num_classes=3)
        np.testing.assert_array_equal(matrix, [[1, 0, 0], [0, 0, 1], [0, 0, 2]])
        self.assertEqual(summary["accuracy_pct"], 75)
        self.assertAlmostEqual(summary["mpca_pct"], 200 / 3)
        partial, _ = measures([0, 2], [0, 2], num_classes=3)
        self.assertIsNone(partial["mpca_pct"])
