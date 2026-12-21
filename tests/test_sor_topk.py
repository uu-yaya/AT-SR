"""V12。真实身份留在验封后，排序只用匿名组内数值位次和原槽位。"""

from unittest import TestCase
from unittest.mock import patch
import numpy as np
from tests.test_sor_writeback import upstream
from tests.test_sor_blce import critical
from tests.test_sor_offsets import prepare, predict, score
from utils.experiment import sor_cli
from utils.experiment.predict import sor_topk as top, sor_writeback
from utils.experiment.predict.sor import full_alarm
from utils.experiment.scoring import sor_topk as audit
from utils.io import read


class Order(TestCase):
    def test_global_numeric_ties(self):
        # 每段两行同分，第二行进入完整决定。成员令牌及局部行次序刻意与数值键相反。
        members = [dict(position=p, token=f"{1337 - p:064x}") for p in range(1337)]

        def blocks(size):
            items = list(reversed(members))
            for i in range(0, len(items), size):
                yield [
                    (m, [(2.0, 11, 5, 3, 0, False), (2.0, 2, 7, 6, 1, True)], 0)
                    for m in items[i : i + size]
                ]

        for n in (1, 113, 1337):
            order, c = top.rank(members, blocks(n))
            self.assertEqual((c["N"], c["K"], c["M"]), (2674, 1337, 0))
            self.assertEqual(
                [p[:2] for p in order[:1337]],
                [(i, j) for i in range(668) for j in (1, 0)] + [(668, 1)],
            )
        for bad in (members[:-1], members[:-1] + members[:1], members[::-1]):
            with self.assertRaises(ValueError):
                top.rank(bad, blocks(1))

    def test_by_score_then_slot_frame_joint(self):
        m = dict(position=0, token="a")
        rows = [
            (3.0, 2, 10, 2, 0, False),
            (3.0, 2, 10, 1, 1, True),
            (3.0, 2, 3, 4, 2, False),
            (np.nextafter(3.0, 4.0), 7, 12, 2, 3, True),
        ]
        order, counts = top.rank([m], [[(m, rows, 1)]])
        self.assertEqual([x[1] for x in order], [3, 2, 1, 0])
        self.assertEqual(counts["K"] + counts["M"], 3)
        for values, k in (([], 0), ([rows[0]], 0), ([rows[1]], 1)):
            _, counts = top.rank([m], [[(m, values, 2)]])
            self.assertEqual(
                (counts["N"], counts["K"], counts["M"]), (len(values), k, 2)
            )

    def test_fixed_write_without_evidence_at_budget_edges(self):
        z = dict(
            raw=np.zeros((20, 1, 17, 2)),
            persons=np.array([9]),
            observed=np.ones((20, 1, 17), dtype=bool),
            occupied=np.ones(1, dtype=bool),
            score=np.full((16, 1, 17), 2.0),
        )
        m = dict(position=0, token="a")
        idx = np.array([[0, 6, 0, 0], [0, 7, 0, 1], [0, 8, 0, 2]])
        for n, k in ((0, 0), (1, 0), (1, 1)):
            with self.subTest(n=n, k=k):
                decision = np.array([bool(k), True, False])
                mask = np.zeros_like(z["observed"])
                mask[tuple(idx[:, 1:].T)] = decision
                d = dict(
                    idx=idx,
                    available=np.array([bool(n), True, False]),
                    candidate_xy=np.array([[2.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]),
                    accepted=mask,
                    decision=decision,
                    has_evidence=np.array([bool(n), False, False]),
                )
                order, counts = top.rank([m], [[top.candidates(m, z, d)]])
                self.assertEqual([counts[q] for q in ("N", "K", "M")], [n, k, 1])
                by_row = {i: j for j, (_, i, *_) in enumerate(order, 1)}
                out = top.write(z, d, by_row, k)
                audit.verify_result(z, d, out, by_row, k)
                self.assertEqual(out["decision"].tolist(), decision.tolist())
                self.assertEqual(int(out["accepted"].sum()), 1 + k)
                self.assertEqual(int(out["changed"].sum()), k)

    def test_critical(self):
        z = critical()
        z["persons"] = np.arange(2)
        d = sor_writeback.compute(z, full_alarm(z), "O-FB")
        self.assertEqual(d["ext"].tolist(), [0.18359375000000006, 0.18359375])
        m = dict(position=0, token="f")
        order, c = top.rank([m], [[top.candidates(m, z, d)]])
        self.assertEqual((c["N"], c["K"], c["M"]), (2, 1, 0))
        by_row = {i: j for j, (_, i, *_) in enumerate(order, 1)}
        result = top.write(z, d, by_row, c["K"])
        self.assertEqual(int(result["accepted"].sum()), 1)
        audit.verify_result(z, d, result, by_row, 1)
        with self.assertRaises(ValueError):
            audit.verify_result(
                z, d, dict(result, rank=result["rank"][::-1]), by_row, 1
            )

    def test_pipeline(self):
        f, pad, c7 = upstream(self)
        conds = ["C0", "C4", "C7"]
        b = predict(f, prepare(f, pad, "2.3B", conds, c7_run=str(c7)), "writeback")

        legacy = prepare(f, pad, "2.3C", ["C4"])
        self.assertNotIn("parent_sha256", read(legacy))
        predict(f, legacy, "topk", "wrong-source", blocked="registration")
        prepare(f, pad, "2.3C", ["C4"], writeback_run=str(b), blocked="writeback_run")

        def prep(keys, **kw):
            return prepare(f, None, "2.3C", keys, writeback_run=str(b), **kw)

        with (
            patch(
                "utils.experiment.predict.sor_candidates.candidate_rows",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.predict.sor_gates.write", side_effect=AssertionError
            ),
        ):
            ticket = prep(conds[::-1])
            run = predict(f, ticket, "topk")
            rev = f.cli(
                sor_cli.predict,
                "--sor",
                ticket,
                "--method",
                "topk",
                "--reverse-members",
                "--block-size",
                "1",
                "--run-name",
                "reverse",
            )
            with (
                patch.object(top, "rank", side_effect=AssertionError),
                patch.object(top, "write", side_effect=AssertionError),
            ):
                first = read(score(f, run, stage="topk"))
                self.assertEqual(first["actual"], 14)
                self.assertEqual(
                    read(score(f, rev, stage="topk"))["report"], first["report"]
                )
                self.assertEqual(len(first["report"]["rounds"]), 7)
            sub = predict(f, prep(["C7", "C0"], draws=[1]), "topk")
            r = read(score(f, sub, stage="topk"))
            self.assertEqual(
                r["report"]["rounds"],
                [
                    v
                    for v in first["report"]["rounds"]
                    if v["condition"] == "C0"
                    or (v["condition"], v["draw"]) == ("C7", 1)
                ],
            )
            prep(["C3"], blocked="coverage")
            p = b / (read(b / "predictions.json")[-1]["token"] + ".npz")
            data = p.read_bytes()
            try:
                p.write_bytes(data[:-1])
                with patch.object(top, "rank", side_effect=AssertionError):
                    predict(f, ticket, "topk", "broken", blocked="digest")
                self.assertFalse((ticket.parents[1] / "seals/broken.ref").exists())
                score(f, run, stage="topk", blocked="digest")
            finally:
                p.write_bytes(data)
            self.assertEqual(
                read(score(f, run, stage="topk"))["report"], first["report"]
            )

    def test_anonymous_faults_before_ranking(self):
        from utils.io import save, sha
        from utils.experiment.inputs.build import fingerprint
        from copy import deepcopy

        f, pad, _ = upstream(self)
        b = predict(f, prepare(f, pad, "2.3B", ["C4"]), "writeback")
        ticket = prepare(f, None, "2.3C", ["C4"], writeback_run=str(b))
        base = ticket.parents[1]
        reg = base / "prepared.json"
        ptr = base / "prepared.ref"
        saved = read(reg)
        public = read(ticket)
        self.assertEqual(set(public), {"schema", "parent_sha256", "mode", "groups"})
        for mode in (
            "missing",
            "mixed",
            "swapped",
            "duplicate",
            "replacement",
            "group",
        ):
            doc = deepcopy(public)
            g, other = doc["groups"][:2]
            if mode == "missing":
                g["members"].pop()
            elif mode == "mixed":
                g["members"][0] = other["members"][0]
            elif mode == "swapped":
                g["members"].reverse()
            elif mode == "duplicate":
                g["members"][0] = g["members"][1]
            elif mode == "replacement":
                g["members"][0]["result"] = other["members"][0]["result"]
            else:
                doc["groups"].pop()
            bad = ticket.with_name(fingerprint(doc) + ".json")
            save(bad, doc)
            save(reg, dict(saved, public=bad.stem))
            ptr.write_text(sha(reg) + "\n")
            with patch.object(top, "rank", side_effect=AssertionError):
                predict(f, bad, "topk", mode, blocked="projection")
            self.assertFalse((base / "seals" / (mode + ".ref")).exists())
        save(reg, saved)
        ptr.write_text(sha(reg) + "\n")
        private = base / "private.json"
        original = top.rank

        def spy(*args):
            private.read_bytes()
            return original(*args)

        with patch.object(top, "rank", side_effect=spy):
            predict(f, ticket, "topk", "restricted", blocked="outside observable")

        def wrong(*args):
            choices, counts = original(*args)
            counts["N"] += 1
            return choices, counts

        with patch.object(top, "rank", side_effect=wrong):
            predict(f, ticket, "topk", "inconsistent", blocked="census")
        self.assertFalse((base / "seals/inconsistent.ref").exists())
        writer = top.write

        def misplace(*args):
            obj = writer(*args)
            obj["rank"] = obj["rank"][::-1].copy()
            return obj

        with patch.object(top, "write", side_effect=misplace):
            predict(f, ticket, "topk", "output-swap", blocked="rank")
        self.assertFalse((base / "seals/output-swap.ref").exists())
        run = predict(f, ticket, "topk", "restored")
        self.assertEqual(read(score(f, run, stage="topk"))["actual"], 6)

    def test_score_recomputes_rank_before_binding(self):
        from utils.io import save, sha

        f, pad, _ = upstream(self)
        b = predict(f, prepare(f, pad, "2.3B", ["C4"]), "writeback")
        ticket = prepare(f, None, "2.3C", ["C4"], writeback_run=str(b))
        run = predict(f, ticket, "topk")
        index = run / "predictions.json"
        seal = run / "predictions_frozen.json"
        pointer = ticket.parents[1] / "seals" / (run.name + ".ref")
        doc = read(index)
        member = doc[0]["members"][0]
        p = run / (member["token"] + ".npz")
        originals = {a: a.read_bytes() for a in (p, index, seal, pointer)}
        try:
            with np.load(p) as data:
                altered = dict(data)
            altered["rank"][0] += 1
            np.savez_compressed(p, **altered)
            member["topk"] = sha(p)
            save(index, doc)
            save(seal, dict(read(seal), sha256=sha(index)))
            pointer.write_text(sha(seal) + "\n")
            with patch(
                "utils.experiment.inputs.sor_topk.bind", side_effect=AssertionError
            ):
                score(f, run, stage="topk", blocked="rank")
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
        self.assertEqual(read(score(f, run, stage="topk"))["actual"], 6)
