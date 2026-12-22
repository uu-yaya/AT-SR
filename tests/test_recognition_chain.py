"""仅验证合成封存的配对与调用来源。"""

from copy import deepcopy
import unittest
from utils.experiment import recognition_contract as rc, recognition_evidence as ev
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.scoring import recognition_chain as chain


class Chain(unittest.TestCase):
    def test_previous_without_a_hit_only_records_the_attempt(self):
        entry = "--predict-comparison"
        grant = "1" * 64
        cmd = [entry, "grant.json", "--output-root", "o", "--grant-sha256", grant]
        extra = ["--previous", "p/seal.json", "--previous-sha256", "4" * 64]
        self.assertIsNone(chain._options(cmd, entry, grant, None))
        self.assertEqual(chain._options(cmd + extra, entry, grant, None), "4" * 64)
        self.assertEqual(chain._options(cmd + extra, entry, grant, "4" * 64), "4" * 64)
        for bad in [
            extra[:2],
            extra[2:],
            extra[:-1] + ["?"],
            extra + extra,
            ["--previous", "other.json", *extra[2:]],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                chain._options(cmd + bad, entry, grant, None)
        with self.assertRaises(ValueError):
            chain._options(cmd + extra, entry, grant, "3" * 64)

    def test_shared_empty_template(self):
        jobs = {}
        for n, item in rc.expand(["all"]).items():
            # C3–7 每轮同一空槽模板，按位置去重与按片段去重的分母不同。
            shared = item["method"] == rc.FULL and item["condition"] in {
                "C3",
                "C4",
                "C5",
                "C6",
                "C7",
            }
            jobs[fp(n)] = dict(
                method=item["method"],
                basis="base",
                inputs=[n + "a", n + "b", n + "c", "empty" if shared else n],
            )
        ticket = dict(
            jobs=jobs,
            assignment=[i % 4 for i in range(1337)],
            members=list(rc.tokens()),
        )
        case = fp([rc.FULL, "empty", "base"])
        impact = chain.impact(ticket, [case])
        self.assertEqual(len(impact["pieces"]), 15)
        self.assertEqual(impact["references"], 5010)
        self.assertEqual(len(impact["member_indices"]), 334)
        self.assertEqual(len(impact["table62"]), 7)
        self.assertNotIn("C14/RMFM", impact["table62"])
        self.assertTrue(
            {"60", "17", "18a", "C4-C13", "18b/C5", "20/C6"} <= set(impact["groups"])
        )
        self.assertIn("62/C14/RMFM", impact["can_continue"])
        self.assertFalse(any(x.startswith("w/o ") for x in impact["groups"]))
        self.assertTrue(impact["requires_full_interval_recheck"])
        self.assertEqual(len(impact["direct_intervals"]), 11)
        self.assertEqual(impact["unaffected_intervals"], ["62/C14/RMFM"])
        rm = jobs[fp(rc.name("w/o RMFM", "C14", 1))]
        isolated = chain.impact(ticket, [ev.task_ids(rm)[0]])
        self.assertEqual(set(isolated["groups"]), {"62/C14/RMFM", "19b"})
        self.assertEqual(isolated["direct_intervals"], ["62/C14/RMFM"])
        self.assertIn("60", isolated["can_continue"])

    def test_link_including_call_and_source(self):
        job = dict(method=rc.FULL, basis="b", inputs=["x"], source="registered")
        ident = ev.task_ids(job)[0]
        old: dict = dict(
            grant=dict(admission_sha256="a"),
            ticket=dict(
                jobs={"j": job}, windows={"x": "pin"}, members=["1"], assignment=[0]
            ),
            before={"p": "model"},
            cases={ident: dict(input="x", file="x", call="batch", scores=[0.0] * 8)},
        )
        new = deepcopy(old)
        new.update(reused=[ident], previous="pinned")
        chain.link(new, old, "pinned")
        for field in (
            "call",
            "previous",
            "version",
            "job",
            "missed",
            "admission",
            "window",
        ):
            with self.subTest(field=field):
                bad = deepcopy(new)
                if field == "window":
                    bad["ticket"]["windows"]["x"] = "different"
                if field == "call":
                    bad["cases"][ident]["call"] = "elsewhere"
                if field == "previous":
                    bad["previous"] = "replaced"
                if field == "version":
                    bad["before"]["p"] = "another"
                if field == "job":
                    bad["ticket"]["jobs"]["j"]["source"] = "changed"
                if field == "missed":
                    bad["reused"] = []
                if field == "admission":
                    bad["grant"]["admission_sha256"] = "elsewhere"
                with self.assertRaises(ValueError):
                    chain.link(bad, old, "pinned")
