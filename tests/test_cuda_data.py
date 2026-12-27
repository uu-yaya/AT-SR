"""只用合成窗测试正式输入包，避免任何真实划分或监督依赖。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from utils.io import bits, sha
from utils.experiment import cuda_data as data, cuda_data_prepare as prepare
from utils.experiment.inputs.build import fingerprint
from utils.experiment.mpgcn_contract import contract
from utils.experiment.predict.mpgcn_direct import fixture, reference


class Data(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.parts, pins, self.inputs, self.outputs = {}, {}, {}, {}
        for split, video in (("train", 1), ("validation", 2)):
            keys = [[video, 99], [video, 100]]
            labels = self.root / f"{split}.labels.json"
            labels.write_text(
                json.dumps([[video, 99, "r-winpoint"], [video, 100, "l_pass"]])
            )
            xy, ball, feats = [], [], []
            for _, anchor in keys:
                d = fixture()
                # 有限占位符在入包前按真实原生缺失置零，另测浮点相减及原始球顺序。
                d["xy"][~d["observed"]] = 0
                d["xy"][0, 3, 1] = (0.5, 0.125)
                d["observed"][0, 3, 1] = True
                d["xy"][5, 6, 1] += video * anchor / 8
                d["ball"][10, 0] += video * anchor
                xy.append(d["xy"])
                ball.append(d["ball"])
                feats.append(reference(d))
            self.outputs[split] = np.stack(feats)
            self.inputs[split] = dict(
                xy=np.array(xy, "<f4"),
                ball=np.array(ball, "<i8"),
                angles=self.outputs[split][:, 2, 2:, :, :, 0],
            )
            path = self.root / f"{split}.inputs.npz"
            np.savez_compressed(path, **self.inputs[split])
            expected = [bits(row) for row in feats]
            self.parts[split] = dict(
                keys=keys,
                sources=fingerprint(split),
                inputs_sha256=sha(path),
                clean_ref=expected,
                labels_sha256=sha(labels),
            )
            pins[split] = dict(
                size=len(keys),
                videos=1,
                identity=fingerprint([[split, *key] for key in keys]),
                sources=fingerprint(split),
                clean_ref=fingerprint(expected),
                labels=sha(labels),
            )
        self.enterContext(patch.dict(data.PINS, pins, clear=True))
        self.document = dict(
            schema=data.SCHEMA, contract=contract(), partitions=self.parts
        )
        self.pin = self.issue()

    def issue(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.document))
        return sha(path)

    def test_rebuild_without_any_label_file(self):
        for split in self.parts:
            (self.root / f"{split}.labels.json").unlink()
        train, x, val, y = data.load_inputs(self.root, self.pin)
        self.assertEqual(train, ["train/1-99", "train/1-100"])
        self.assertEqual(val, ["validation/2-99", "validation/2-100"])
        for split, tensor in (("train", x), ("validation", y)):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(bits(tensor.numpy()), bits(self.outputs[split]))

    def test_separate_label_roles_and_class_aliases(self):
        for split in self.parts:
            with patch.object(data, "_checked", wraps=data._checked) as witness:
                labels = data.load_labels(self.root, self.pin, split)
            self.assertEqual(
                [call.args[0].name for call in witness.call_args_list],
                ["manifest.json", f"{split}.labels.json"],
            )
            self.assertEqual(labels.dtype, torch.long)
            self.assertEqual(labels.tolist(), [6, 5])
        with (
            patch.object(data, "_checked", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            data.load_labels(self.root, self.pin, "test")

    def test_wrong_pin_order_or_annotation(self):
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            data.load_inputs(self.root, "0" * 64)
        key = "validation"
        labels = self.root / f"{key}.labels.json"
        labels.write_text(labels.read_text().replace("l_pass", "r_pass"))
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            data.load_labels(self.root, self.pin, key)
        self.parts[key]["labels_sha256"] = sha(labels)
        with self.assertRaisesRegex(ValueError, "wrong keys"):
            data.load_labels(self.root, self.issue(), key)
        self.parts[key]["labels_sha256"] = data.PINS[key]["labels"]
        self.parts[key]["keys"].reverse()
        with self.assertRaisesRegex(ValueError, "wrong keys"):
            data.load_inputs(self.root, self.issue())

    def test_changed_human_ball_angles_and_extra_columns(self):
        key = "train"
        path = self.root / f"{key}.inputs.npz"
        path.write_bytes(b"changed")
        with (
            patch.object(np, "load", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            data.load_inputs(self.root, self.pin)
        for field, index in (
            ("xy", (0, 3, 1, 2, 1)),
            ("ball", (1, 15, 1)),
            ("angles", (1, 0, 3, 12)),
        ):
            arrays = {k: a.copy() for k, a in self.inputs[key].items()}
            arrays[field][index] += 1
            np.savez_compressed(path, **arrays)
            self.parts[key]["inputs_sha256"] = sha(path)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "Clean-Ref mismatch"),
            ):
                data.load_inputs(self.root, self.issue())
        np.savez_compressed(path, **self.inputs[key], labels=np.ones(2))
        self.parts[key]["inputs_sha256"] = sha(path)
        with self.assertRaisesRegex(ValueError, "unexpected input fields"):
            data.load_inputs(self.root, self.issue())

    def test_only_group_field_escapes_private_preparation(self):
        for split, video in (("train", 1), ("validation", 2)):
            source = self.root / "videos" / str(video) / "annotations.txt"
            source.parent.mkdir(parents=True)
            source.write_bytes(
                b"100.jpg r-winpoint \xff PERSON\r\n99.jpg l_pass 123 OTHER\n"
            )
            part = dict(
                rows=[
                    dict(video=video, anchor=a, hashes=dict(labels=sha(source)))
                    for a in (99, 100)
                ]
            )
            dest = self.root / f"{split}.minimal.json"
            info, records = prepare.prepare_labels(part, split, self.root, dest)
            self.assertEqual(info["labels_sha256"], sha(dest))
            self.assertEqual(len(records), 2)
            self.assertEqual(
                json.loads(dest.read_bytes()),
                [[video, 99, "l_pass"], [video, 100, "r-winpoint"]],
            )
            source.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                prepare.prepare_labels(part, split, self.root, dest)
