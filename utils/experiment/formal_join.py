"""按匿名预测成员、原片段与处理分支联接涉及范围。只读，不运行网络。"""

import argparse
from fractions import Fraction
from pathlib import Path
from statistics import median
from utils.io import need
from . import formal_local as local
from . import formal_network as network
from . import preflight_scoring_tables as tab
from .preflight_scoring_cases import _population
from .pad_contract import checked_json, key


def scope(rep, local_doc):
    rows = []
    for pair in rep["table62"]:
        c, m = pair["condition"], pair["module"]
        parts = []
        for r in pair["rounds"]:
            d = r["draw"]
            data = local_doc["versions"][f"{c}-{d}"]["ablations"][m]
            total = data["counts"]
            ids = data["indices"]
            need(
                data["nonfinite"] == 0
                and all(len(set(ids[h])) == total[h] for h in ("local", "input")),
                "Inconsistent local support",
            )
            affected = set(r["indices"]["prediction"])
            need(
                affected <= set(ids["input"]) | set(data["nonzero_small"]),
                "Class change without a feature change",
            )
            need(
                r["pf"] + r["nf"] + r["wrong_to_wrong"]
                == r["changed"]
                == len(affected),
                "Change identity",
            )
            part = dict(
                draw=d,
                local=total["local"],
                input=total["input"],
                prediction=r["changed"],
                pf=r["pf"],
                nf=r["nf"],
                other=r["wrong_to_wrong"],
                indices=dict(**ids, **r["indices"]),
            )
            if m == "OFMR":
                part.update(
                    figure18a=data["figure18a"],
                    figure18b=next(
                        z
                        for z in rep["figure18b"]
                        if (z["condition"], z["draw"]) == (c, d)
                    ),
                )
            if m == "RMFM":
                need(ids["local"] == ids["input"], "RMFM scope mismatch")
            parts.append(part)
        rows.append(
            dict(
                condition=c,
                module=m,
                method=pair["method"],
                rounds=parts,
                summary={
                    k: tab.summary([p[k] for p in parts])
                    for k in ("local", "input", "prediction", "pf", "nf", "other")
                },
            )
        )
    return rows


def competing(score, label):
    runner = max((i for i in range(8) if i != label), key=score["scores"].__getitem__)
    return dict(
        prediction=score["prediction"],
        competitor=runner,
        truth=label,
        margin=score["scores"][label] - score["scores"][runner],
        scores=score["scores"],
    )


def choose(groups):
    kinds = ("corrected", "still_wrong")
    by = {
        (c, k): [g for g in groups if g["condition"] == c and g["counts"][k]["lower"]]
        for c in ("C5", "C6")
        for k in kinds
    }
    paired = next((c for c in ("C5", "C6") if all(by[c, k] for k in kinds)), None)
    out = {}
    for k in kinds:
        valid = by[paired, k] if paired else (by["C5", k] or by["C6", k])
        if not valid:
            out[k] = None
            continue
        selection = min(valid, key=lambda z: z["draw"])
        values = [
            selection["links"][i] for i in selection["counts"][k]["selected_indices"]
        ]
        mid = median(Fraction(z["delta"]) for z in values)
        chosen = min(
            values,
            key=lambda z: (abs(Fraction(z["delta"]) - mid), z["video"], z["anchor"]),
        )
        out[k] = dict(
            **chosen,
            condition=selection["condition"],
            draw=selection["draw"],
            median=float(mid),
            population=len(values),
        )
    return out


def link(x, table_pin, local_pin):
    root = x / "recognition"
    source = x / "local-metrics"
    rep = checked_json(root / "tables.json", table_pin)
    binding = checked_json(root / "binding.json", rep["binding"])
    y = binding["labels"]
    need(binding["approval"] == rep["approval"], "Different scoring version")
    ledger = checked_json(x / "network-output/final.json", rep["approval"])
    local_doc = local.summary(source, local_pin)
    need(local_doc["network"] == rep["origin"]["input_index"], "Wrong local version")
    scope_table = scope(rep, local_doc)

    def rows(k):
        return checked_json(
            network.filename(x / "network-output", k), ledger["pins"][k]
        )["rows"]

    clean = rows(tab.CLEAN)
    groups = []
    for state in rep["table60"]:
        c, d = state["condition"], state["draw"]
        if c not in ("C5", "C6"):
            continue
        detail = list(local.iter_rows(source, c, d, "AT-SR", digest=local_pin))
        pop = _population(state["codes"], detail)
        left, right = rows(state["raw"]), rows(state["full"])
        links = []
        for j, (a, b, detail_row, code) in enumerate(
            zip(left, right, detail, state["codes"], strict=True)
        ):
            need(
                j == detail_row["index"]
                and binding["keys"][j] == [detail_row["video"], detail_row["anchor"]]
                and detail_row["token"] == a["member"] == b["member"]
                and detail_row["clean_token"] == clean[j]["member"]
                and code
                == "".join(
                    "1" if r["prediction"] == y[j] else "0" for r in (clean[j], a, b)
                ),
                "Member-level mismatch",
            )
            links.append(
                dict(
                    index=j,
                    token=detail_row["token"],
                    code=code,
                    video=detail_row["video"],
                    anchor=detail_row["anchor"],
                    raw=competing(a, y[j]),
                    full=competing(b, y[j]),
                    clean=competing(clean[j], y[j]),
                    local=detail_row["local"],
                    input=detail_row["input"],
                    delta=detail_row["nme_off"]["delta"],
                    nme_off=detail_row["nme_off"],
                    nme_miss=detail_row["nme_miss"],
                    gfr=detail_row["gfr"],
                    umr=detail_row["umr"],
                )
            )
        changed = dict(
            local=sum(bool(r["local"]) for r in links),
            input=sum(bool(r["input"]) for r in links),
            prediction=state["changed"],
            pf=state["pf"],
            nf=state["nf"],
            other=state["wrong_to_wrong"],
        )
        need(
            changed["prediction"] == changed["pf"] + changed["nf"] + changed["other"]
            and pop["corrected"]["total"] == changed["pf"],
            "Inconsistent affected clips",
        )
        groups.append(
            dict(condition=c, draw=d, counts=pop, links=links, changed=changed)
        )
    need(len(groups) == 6 and len(scope_table) == 8, "Incomplete paired report")
    result = dict(
        tables=table_pin,
        local=local_pin,
        table62b=scope_table,
        groups=groups,
        figure20=choose(groups),
    )
    return network.write(root / "links.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("table_pin")
    parser.add_argument("local_pin")
    args = parser.parse_args()
    print("LINKS", link(args.base.resolve(), key(args.table_pin), key(args.local_pin)))
