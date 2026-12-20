"""同一对已验封预测的 D1 报告。各项独立消费逐点数据和同一组整数计数。"""

from collections import defaultdict
from pathlib import Path

from utils.io import need, save, sha
from ..inputs.batch_records import identity, versions
from . import detection, pad_alarms, pad_cases, pad_metrics, pad_transitions

REPORTS = {
    "metrics": pad_metrics,
    "transitions": pad_transitions,
    "alarms": pad_alarms,
    "cases": pad_cases,
}


def round_counts(clips):
    return {
        side: detection.aggregate_detection_metrics(row[side] for row in clips)
        for side in ("A", "B")
    }


def validate_rounds(conditions, keys):
    expected = versions(conditions)
    need(
        len(keys) == len(expected) and set(keys) == set(expected),
        "Missing, repeated or unexpected PAD round",
    )


def presentation(value, digits):
    if isinstance(value, list):
        return [presentation(item, digits) for item in value]
    if isinstance(value, dict):
        return {k: presentation(v, digits) for k, v in value.items()}
    return round(value, digits) if isinstance(value, float) else value


def write(folder, name, data):
    path = folder / (name + ".json")
    save(path, data)
    return dict(file=path.name, sha256=sha(path))


def clip_rates(data, truth):
    rates = {}
    for side, z in data.items():
        m = detection.detection_metrics(
            frames=z["frames"],
            detection_domain=z["detection_domain"],
            can=z["can"],
            alarm=z["alarm"],
            reference_observed=truth["reference_observed"],
            missing=truth["missing"],
            offset=truth["offset"],
        )
        need(
            m["prec"]["denominator"] == m["rec"]["numerator"] + m["uar"]["numerator"],
            "Total alarms differ from hits plus unperturbed alarms",
        )
        rates[side] = m
    return rates


class Reports:
    def __init__(self, names, digits, record):
        record.update(requested_reports=names, report_state="input_error")
        need(
            len(set(names)) == len(names) and set(names) <= REPORTS.keys(),
            "Invalid or duplicate PAD report",
        )
        self.cases = pad_cases.Cases(record) if "cases" in names else None
        required = set(names)
        if self.cases:
            required.remove("cases")
            required.update(("transitions", "alarms"))
        self.modules = {name: REPORTS[name] for name in sorted(required)}
        self.digits = digits
        self.groups: dict = defaultdict(list)
        self.seen: set = set()
        for module in (detection, *self.modules.values()):
            if not module.__file__:
                raise ValueError("Missing report implementation")
            path = Path(module.__file__)
            record["implementation"][path.name] = sha(path)
        record["implementation"]["pad_reports.py"] = sha(__file__)
        if "alarms" in required:
            for filename in ("manifests.py", "missing.py"):
                record["implementation"][filename] = sha(
                    Path(__file__).parents[1] / "inputs" / filename
                )

    def add(self, member, data, truth):
        key = identity(member)
        need(key not in self.seen, f"Repeated PAD member {key}")
        self.seen.add(key)
        rates = clip_rates(data, truth)
        if member["condition"] in ("C0", "C1", "C2"):
            need(not truth["offset"].any(), "Unexpected artificial offset")
        member["rates"] = rates
        member["analysis"] = {
            name: module.clip(member, data["A"], data["B"], truth)
            for name, module in self.modules.items()
        }
        if "transitions" in self.modules and member["condition"] in ("C5", "C6"):
            pad_transitions.verify(
                member["analysis"]["transitions"], data["A"], data["B"], truth
            )
        if "alarms" in self.modules:
            pad_alarms.verify(member["analysis"]["alarms"], data["A"], data["B"], truth)
        if self.cases:
            self.cases.add(member, data)
        self.groups[key[3:]].append(member)

    def publish(self, folder, rows, conditions, record, reload_pair=None):
        need(
            len(rows) == len(self.seen)
            and self.seen == {identity(row) for row in rows},
            "Missing or replaced PAD member",
        )
        validate_rounds(conditions, self.groups)
        reports: dict = {k: [] for k in self.modules}
        for condition, draw in versions(conditions):
            batch = self.groups[condition, draw]
            seed = batch[0]["seed"]
            record["current_round"] = dict(condition=condition, draw=draw)
            need(
                (seed is None) == (condition == "C0")
                and all(x["seed"] == seed for x in batch),
                "Mismatched PAD seed",
            )
            rates = round_counts([m["rates"] for m in batch])
            for name, module in self.modules.items():
                detail = module.round_data(condition, batch, rates)
                if detail is not None:
                    reports[name].append(
                        dict(
                            condition=condition,
                            draw=draw,
                            seed=seed,
                            clips=len(batch),
                            tokens=[m["token"] for m in batch],
                            rates=rates,
                            **detail,
                        )
                    )
        record.pop("current_round")
        exports = {
            name: module.export(reports[name]) for name, module in self.modules.items()
        }
        if self.cases:
            members = (m for batch in self.groups.values() for m in batch)
            exports["cases"] = self.cases.export(
                members, conditions, reload_pair, exports
            )
        record["reports"] = {
            name: write(folder, name, data) for name, data in exports.items()
        }
        if self.digits is not None:
            record["display"] = write(
                folder,
                "display",
                dict(digits=self.digits, reports=presentation(exports, self.digits)),
            )
        record["report_state"] = "verified"
