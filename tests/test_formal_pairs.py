"""正式输入边界和拒绝检查。完整原包复验由独立命令执行。"""
from pathlib import Path
import tempfile
import unittest

from utils.experiment import formal_pairs as pairs
from utils.experiment import formal_pairs_c13 as c13
from utils.experiment import formal_pairs_source as source


class TestFormalPairs(unittest.TestCase):
    def test_versions(self):
        v = pairs.versions("validation")
        t = pairs.versions("test")
        self.assertEqual((len(v), len(t)), (13, 43))
        self.assertEqual(len(set(t)), 43)
        self.assertEqual(v[-3:], [("C14", i) for i in (1,2,3)])
        self.assertEqual(v[0], ("C0",None))
        self.assertTrue(set(v).issubset(t))
        self.assertEqual(len(v[:-3])*773, 7730)
        self.assertEqual(len(t)*1337, 57491)
        self.assertEqual(pairs.PUBLIC & pairs.TRUTH, {"anchor","token"})

    def test_scope_rejected_before_access(self):
        for args in (("validation","C1",1), ("train","C0",None), ("test","C15",1),
                     ("test","C14",None), ("test","C14",True), ("test","C0",1)):
            with self.assertRaises(ValueError):
                next(pairs.iter_public(None, *args))
        with self.assertRaises(ValueError):
            c13.replay(None, None, None, 1, condition="C4")

    def test_files_cannot_change(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "receipt.json"
            ref = source.freeze(f, {"items": [1,2]})
            self.assertEqual(ref, source.freeze(f, {"items": [1,2]}))
            with self.assertRaises(ValueError):
                source.freeze(f, {"items": [2,1]})
            with self.assertRaises(ValueError):
                source.pinned(f, "0"*64)
            self.assertEqual(source.pinned(f, ref), {"items":[1,2]})

    def test_unverified_chunks_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source.freeze(root / "pins/test-generated.json", {"state":"generated"})
            with self.assertRaises(FileNotFoundError):
                next(pairs.iter_public(root,"test","C13",1))


if __name__ == "__main__":
    unittest.main()
