"""§4.6.1 图 19。每侧独立验封，先审完所在侧的所有片段，再按身份选例。"""

from pathlib import Path
import os


from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from . import presentation_archive as archive
from . import presentation_control_values as controls
from . import presentation_missing_values as values
from .presentation_59a import CLEAN, predictions


QUERY = "missing-examples"
PANELS = {"19a": "C2", "19b": "C14"}
NAMES = {"19a": ["59a/C2", "C2/Mask-Only"], "19b": ["62/C14/RMFM", "Unrepaired:C0"]}
BASE = ["xy", "observed", "persons", "frames", "occupied", "features", "ball", "ball_frames"]
MASK = ["pre", "post", "dependencies"]
FILL = ["fill_coordinates", "fill_post_valid", "fill_M_remain"]


def references(panel, report):
    src = report["figure_sources"][panel]
    need(
        src["condition"] == PANELS[panel]
        and src["lookup"] == ["members", "assignment", "records", "seal.json:cases", "<case>.npz"],
        f"{panel} 归档指针版本错误",
    )
    if panel == "19a":
        return src["references"], report["gaps"]["C2"]["rounds"], "/gaps/C2"
    table = report["table62"]
    indexes = [i for i, r in enumerate(table) if r["module"] == "RMFM" and r["condition"] == "C14"]
    need(len(indexes) == 1, "缺少或重复 C14 对照")
    idx = indexes[0]
    controls.match(table[idx], dict(control="w/o RMFM", full=rc.FULL), "C14")
    return src["references"], table[idx]["rounds"], f"/table62/{idx}"


def paths(panel, path):
    if panel == "19a":
        return dict(
            pairs=path + "/pairs",
            **{k: path + "/motion/" + k + "/figure19a" for k in values.MOTION},
        )
    return dict(
        precision=path + "/precision",
        figure19b=path + "/figure19b",
        **{
            k: path + "/figure19b/" + k
            for k in (
                "candidate",
                "groups",
                "persons",
                "source_frames",
                "eligible_bits",
                "artificial_remaining_bits",
            )
        },
    )


def pieces(panel, draw):
    c = PANELS[panel]
    names = dict(clean=CLEAN, full=rc.name(rc.FULL, c, draw))
    if panel == "19a":
        names.update(raw=rc.name(rc.RAW, c, draw), mask=rc.name("Mask-Only", c, draw))
    else:
        names.update(control=rc.name("w/o RMFM", c, draw))
    return names


def template(panel, draw, index, poses, evidence, ref, private, path, saved, graph):
    c = PANELS[panel]
    where = f"{panel}/{draw}/模板{index}"
    names = pieces(panel, draw)
    jobs = {}
    data = {}
    for role, name in names.items():
        ident = evidence["pieces"][name][index]
        fields = (
            BASE
            + (MASK if role not in ("clean", "raw") else [])
            + (FILL if role in ("control", "full") else [])
        )
        jobs[name] = dict(case=ident, fields=fields)
        data[role] = poses[ident]
    need(
        fp(ref) == fp(dict(draw=draw, template=index, paths=paths(panel, path), jobs=jobs)),
        f"{where} 原件引用、指针或顺序错误",
    )
    base = private["base" if panel == "19a" else "c14"]
    window = base["windows"][f"{c}/{draw}"][index]
    mid = window["miss_id"]
    lookup = base["records"]
    rec = lookup["miss_id"][mid] if panel == "19a" else lookup[mid]
    need(
        fp({k: v for k, v in rec.items() if k != "miss_id"}) == mid == rec["miss_id"]
        and rec["draw"] == draw
        and rec["video"] == index
        and rec["source_id"] == window["source_id"]
        and rec["synthetic"] is True,
        f"{where} 缺失清单或轮次错位",
    )
    calc = values.boundary if panel == "19a" else values.residual
    audit, selection = calc(data, rec, graph, saved, where)
    return dict(index=index, reference=ref, missing_record=rec, checked=audit, candidate=selection)


def choose(rounds, roster, assignment):
    """模板编号不是视频号。片段排序使用评分名册，原帧则取对应的合成模板。"""
    need(
        len(roster) == len(assignment) and len(set(map(tuple, roster))) == len(roster),
        "片段名册重复或数量错误",
    )
    order = sorted(range(len(roster)), key=lambda i: tuple(roster[i][1:]))
    chosen = None
    for row in rounds:
        group = row["templates"]
        candidates = [i for i in order if group[assignment[i]]["candidate"] is not None]
        row.update(
            candidates=candidates, qualified=len(candidates), excluded=len(roster) - len(candidates)
        )
        if chosen is None and candidates:
            idx = candidates[0]
            chosen = dict(
                draw=row["draw"],
                member=idx,
                template=assignment[idx],
                key=roster[idx],
                **group[assignment[idx]]["candidate"],
            )
    return chosen


def skeleton(xy, observed):
    return [p.tolist() if valid else None for p, valid in zip(xy, observed, strict=True)]


def scene(panel, chosen, evidence, poses):
    names = pieces(panel, chosen["draw"])
    data = {k: poses[evidence["pieces"][name][chosen["template"]]] for k, name in names.items()}
    clean = data["clean"]
    slot = chosen["slot_index"]
    frames = chosen["frames"] if panel == "19a" else [chosen["point"][2]]
    focus = frames[2] if panel == "19a" else frames[0]
    wide = [
        skeleton(x, y) for x, y in zip(clean["xy"][focus], clean["observed"][focus], strict=True)
    ]
    local = {}
    for name in ("clean", "raw", "full") if panel == "19a" else ("clean", "full"):
        pose = data[name]
        xy = pose["fill_coordinates" if name == "full" else "xy"]
        obs = pose["fill_post_valid" if name == "full" else "observed"]
        local[name] = [skeleton(xy[t, slot], obs[t, slot]) for t in frames]
    return dict(
        overview=wide,
        focus=focus,
        local=local,
        frame_ids=frames,
        anchor=int(clean["anchor"]),
        source_frames=clean["frames"].tolist(),
        persons=clean["persons"].tolist(),
        ball=clean["ball"][10:30].tolist(),
        ball_frames=clean["ball_frames"][10:30].tolist(),
    )


def rebuild(panel, receipt, digest, seal=None, binding=None):
    receipt = Path(os.path.abspath(receipt))
    run = archive.document(receipt, digest)
    need(run["entry"] == archive.MATRIX and panel in PANELS, "图 19 需要联合评分")
    sealed = (
        Path(os.path.abspath(seal))
        if seal
        else archive.sibling(receipt, archive.option(run["command"], archive.MATRIX), "seal.json")
    )
    private = binding or archive.sibling(
        receipt, archive.option(run["command"], "--binding"), "binding.json"
    )
    report, evidence = archive.open_archive(
        receipt, digest, sealed, private, names=rc.expand(NAMES[panel])
    )
    predictions(report, evidence)
    identity = archive.document(private, evidence["source"]["grant"]["binding_sha256"])
    graph = values.layout()
    poses = {}
    for ident in evidence["cases"]:
        with controls.raw(sealed.parent, evidence, ident) as z:
            poses[ident] = {
                k: z[k] for k in BASE + MASK + FILL + ["anchor", "joints"] if k in z.files
            }
            need(poses[ident]["joints"].tolist() == list(range(17)), f"{ident} 关节编号错误")
    draws = rc.config()["draws"]
    count = len(evidence["pieces"][CLEAN])
    refs, source, root = references(panel, report)
    need(len(refs) == len(draws) * count and len(source) == len(draws), f"{panel} 缺轮次或模板")
    rounds = []
    for i, (draw, row) in enumerate(zip(draws, source, strict=True)):
        names = pieces(panel, draw)
        a, b = (
            (names["raw"], names["mask"]) if panel == "19a" else (names["control"], names["full"])
        )
        controls.match(row, dict(draw=draw, a=a, b=b), f"{panel}/{draw}")
        need(len(row["templates"]) == count, f"{panel}/{draw} 模板数错误")
        group = [
            template(
                panel,
                draw,
                j,
                poses,
                evidence,
                refs[i * count + j],
                identity,
                f"{root}/rounds/{i}/templates/{j}",
                src,
                graph,
            )
            for j, src in enumerate(row["templates"])
        ]
        rounds.append(dict(draw=draw, templates=group))
    chosen = choose(rounds, rc.roster(), evidence["assignment"])
    sample = scene(panel, chosen, evidence, poses) if chosen else None
    reason = (
        None if chosen else ("no_two_boundaries" if panel == "19a" else "no_evaluable_component")
    )
    return dict(
        schema="atsr.presentation.missing.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        panel=panel,
        condition=PANELS[panel],
        graph_sha256=values.GRAPH,
        rounds=rounds,
        selected=chosen,
        reason=reason,
        scene=sample,
        roster=rc.roster(),
        members=rc.tokens(),
        **evidence,
    )


def export(out, query, receipt, receipt_sha256, seal, binding, *, panel=None):
    from .presentation_missing_plot import draw

    need(query == QUERY and (panel is None or panel in PANELS), "未登记图表")
    root = out / query
    root.mkdir()
    verified = {}
    status = {}
    errors = []
    for side in [panel] if panel else PANELS:
        try:
            data = rebuild(side, receipt, receipt_sha256, seal, binding)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ) as exc:
            absent = isinstance(exc, FileNotFoundError) or isinstance(
                exc.__cause__, FileNotFoundError
            )
            status[side] = dict(
                status="needs_source" if absent else "failed", error=f"{type(exc).__name__}: {exc}"
            )
            errors.append(side)
            continue
        verified[side] = data
        status[side] = dict(
            status="selected" if data["selected"] else "omitted",
            reason=data["reason"],
            pieces=len(data["pieces"]),
            cases=len(data["cases"]),
        )
    save(root / "panels.json", status)
    save(root / "detail.json", verified)
    if errors:
        message = "；".join(k + " " + status[k]["error"] for k in errors)
        if all(status[k]["status"] == "needs_source" for k in errors):
            raise FileNotFoundError(message)
        raise ValueError(message)
    active = {k: d for k, d in verified.items() if d["selected"] is not None}
    result = (
        draw(root, active, verified)
        if active
        else dict(automatic="no_eligible_examples", cell_count=0)
    )
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        pieces=len(set().union(*(d["pieces"] for d in verified.values()))),
        cases=len(set().union(*(d["cases"] for d in verified.values()))),
        members=len(rc.tokens()),
        panels=status,
        source=next(iter(verified.values()))["source"],
        template="not_run",
        printing="not_run",
        **result,
    )
