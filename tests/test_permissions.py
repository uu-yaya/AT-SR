import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BlindInferenceTests(unittest.TestCase):
    def test_open_listdir_scandir_and_explicit_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            hidden=base/"evaluation_only"
            hidden.mkdir()
            (hidden/"s1.npz").touch()
            label=base/"train_label.pkl"
            label.touch()
            alias=base/"link"
            alias.symlink_to(hidden,target_is_directory=True)
            code = """from atsr.access import install_blind_guard
import os,sys
from pathlib import Path
root=Path(sys.argv[1]); install_blind_guard(root/'evaluation_only')
for name, callback in [('direct',lambda:open(root/'evaluation_only'/'s1.npz')),('alias',lambda:open(root/'link'/'s1.npz')),('labels',lambda:open(root/'train_label.pkl')),('listdir',lambda:os.listdir(root/'evaluation_only')),('scandir',lambda:os.scandir(root/'link'))]:
    try:callback()
    except PermissionError:continue
    raise AssertionError(name)
"""
            subprocess.run([sys.executable,"-c",code,tmp],check=True)

    def test_no_label_join_before_prediction_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"receipts").mkdir()
            (root/"receipts/inputs_frozen.json").write_text('{"n": 1}')
            command=[sys.executable,"-m","evaluation.cli","score","--run",tmp,"--labels",str(root/"unavailable.csv")]
            proc=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(proc.returncode,0)
            self.assertIn("必须先冻结全部预测",proc.stderr)
            self.assertFalse((root/"scores/scored_roster.csv").exists())
