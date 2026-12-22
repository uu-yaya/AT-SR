import unittest
from copy import deepcopy
from uuid import uuid4
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.inputs.manifests import content
from utils.experiment import recognition_comparison as cc, recognition_table as spec
from utils.experiment.inputs import recognition_comparison as inputs
import numpy as np
from utils.experiment.scoring import recognition_ablation as ab
from utils.experiment.scoring.rmfm import SHAPE
from utils.experiment.inputs import recognition_c14 as c14, recognition_cases as cases


class C14(unittest.TestCase):
    def test_rounding_and_same_count_substitution(self):
        post = np.zeros((*SHAPE, 1))
        post[2, 2, :2, 0, 0] = np.pi / 2
        pre = post.copy()
        pre[2, 2, :2, 0, 0] += [1.01e-6, -0.995e-6]
        x, y = pre.astype(np.float32), post.astype(np.float32)
        p = ab.precision(pre, post, x, y)
        self.assertEqual(p["only_float64"], [[2, 2, 0, 0]])
        self.assertEqual(p["only_float32"], [[2, 2, 1, 0]])
        x[2, 2, :2] = x[2, 2, 1::-1]
        with self.assertRaises(ValueError):
            ab.precision(pre, post, x, y)
        with self.assertRaises(ValueError):
            ab.locations(
                "RMFM",
                [dict(local=True, input=False), dict(local=False, input=True)],
                [0, 1],
                [1, 1],
                [1, 1],
                [1, 1],
            )

    def test_components(self):
        (x, y), doc = probe()
        _, other = probe()
        self.assertEqual((x["logits"].argmax(), y["logits"].argmax()), (0, 1))
        self.assertFalse(ab.changed(x["features"], y["features"]).any())
        for invalid in (False, True, None):
            with self.assertRaises(ValueError):
                ab.review(x, y, invalid)
        with self.assertRaises(ValueError):
            ab.reconcile(doc, deepcopy(doc), fp(doc))
        result = ab.reconcile(doc, other, fp(other))
        self.assertTrue(ab.review(x, y, result))
        with self.assertRaises(ValueError):
            ab.review(x, dict(y, features=x["features"]), result)
        with self.assertRaises(ValueError):
            ab.review(x, dict(y, logits=y["logits"] + 1.0), result)
        with self.assertRaises(ValueError):
            ab.changed(np.array([np.nan], np.float32), np.zeros(1, np.float32))
        for k in ("scores", "tensor", "call"):
            bad = deepcopy(other)
            bad["cases"]["a"][k] = None
            with self.assertRaises(ValueError):
                ab.reconcile(doc, bad, fp(bad))

    def test_generators(self):
        a, b = cc.generators()
        self.assertEqual((a, b), (cases.generator(), inputs.generator()))
        for g in (
            dict(schema=spec.SCHEMA, generator=a),
            dict(schema=cc.SCHEMA, generator=b, base_generator=a),
        ):
            cc.check_generators(g)
            for k in g.keys() - {"schema"}:
                with self.assertRaises(ValueError):
                    cc.check_generators(dict(g, **{k: "1" * 64}))

    def test_roster(self):
        samples, b = cases.generate(["C0"])
        extra = c14.generate(samples, b)
        c14.audit(samples, b, extra)
        altered = deepcopy(extra)
        r = altered["windows"]["C14/1"][0]
        r["sample"] = altered["windows"]["C14/2"][1]["sample"]
        with self.assertRaises(ValueError):
            c14.audit(samples, b, altered)


def probe():
    """专用微差夹具。独立两次用固定线性层实际计算八类分数。"""
    data = np.zeros((2, *SHAPE, 1), np.float32)
    data[1, 0, 0, 0, 0, 0] = np.float32(5e-7)
    w = np.zeros((1, 8), np.float32)
    w[0, 1] = 1
    bias = np.array([2.5e-7, 0, *([-1] * 6)], np.float32)
    logits = data[:, 0, 0, 0, 0] @ w + bias
    model = fp([content(w), content(bias)])
    batch = fp([model, content(data), content(logits)])
    rows = {}
    values = []
    for k, x, y in zip(("a", "b"), data, logits, strict=True):
        rows[k] = dict(
            method="micro",
            input=k,
            tensor=content(x),
            scores=y.tolist(),
            prediction=int(y.argmax()),
            checks={},
            call=batch,
        )
        values.append(dict(features=x, logits=y))
    return values, dict(
        cases=rows,
        before=model,
        after=model,
        version="synthetic-micro-only",
        grant=fp("micro"),
        batches=[batch],
        computed=list(rows),
        execution=dict(id=uuid4().hex, environment=fp("micro")),
        ticket=["a", "b"],
        reused=[],
    )
