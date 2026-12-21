"""V05 仅在核实来源之后解析选中活动。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from utils.io import sha
from utils.readers import volleyball_supervision as labels
from utils.experiment.inputs import mpgcn_supervision as access


class TrainingLabels(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.path = self.root / "1" / "annotations.txt"
        self.path.parent.mkdir()
        self.data = b"21.jpg \xff a\n 12.jpg\tr-winpoint \xff\n1.jpg l_set 3 \xff\r\n"
        self.path.write_bytes(self.data)

    def test_only_selected(self):
        found = labels.fields(self.data, 1, [1, 12])
        self.assertEqual([found[i]["target"] for i in (1, 12)], [1, 6])
        for r in found.values():
            self.assertEqual(self.data[r["start"] : r["stop"]], r["field"].encode())
        with self.assertRaises(ValueError):
            labels.fields(self.data, 2, [1])
        for anchors, raw in [
            ([1, 1], self.data),
            ([True], self.data),
            ([12.0], self.data),
            ([2], self.data),
            ([1], self.data + b"1.jpg l_set\n"),
            ([1], b"1.jpg \n2.jpg r_pass"),
            ([1], b"1.jpg unknown r_set"),
            ([1], b"1.jpg \xff"),
        ]:
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                labels.fields(raw, 1, anchors)

    def test_full_byte_check_first(self):
        source = sha(self.path)
        self.path.write_bytes(self.data.replace(b"21.jpg", b"22.jpg"))
        with (
            patch.object(labels, "fields", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            access.collect(self.root, [(1, 12, source)])
        self.path.write_bytes(self.data)
        with patch.object(labels, "fields", wraps=labels.fields) as extract:
            result = access.collect(self.root, [(1, 1, source), (1, 12, source)])
        self.assertEqual(extract.call_count, 1)
        self.assertEqual([r["anchor"] for r in result["targets"]], [1, 12])
        self.assertEqual(result["sources"][0]["bytes"], len(self.data))
        self.assertEqual(result["sources"][0]["decoded"], 2)
        with self.assertRaises(ValueError):
            access.collect(self.root, [(2, 12, source)])

    def test_wrong_partition_before_snapshot(self):
        with (
            patch.object(access.mpgcn_roster, "read_split", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            access.registration(self.root, [{"split": "validation"}] * 16)
