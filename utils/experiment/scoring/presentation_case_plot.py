"""图 20 的矢量校样。只消费复核完成的合成明细，保留未缩放像素和绘图变换。"""

from math import ceil, floor, log10
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from utils.io import need, save, sha
from ..inputs.build import fingerprint as fp
from .presentation_archive import document
from .presentation_cases import SCHEMA, policy, select
from .presentation_59a import member

LABELS = (
    "右侧二传",
    "左侧二传",
    "右侧扣球",
    "左侧扣球",
    "右侧传球",
    "左侧传球",
    "右侧得分",
    "左侧得分",
)
TITLES = {"corrected": "转为判对", "still_wrong": "仍然判错"}
EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
INK, GRAY, OFF, BLUE = "#142E47", "#536D82", "#BB4815", "#2364A3"
WIDTH = 147.0
XS = (18.0, 55.0, 92.0, 129.0)


def caption(data):
    examples = data["examples"]
    missing = [TITLES[name] for name in data["selection"]["omitted"]]
    note = []
    for ex in examples:
        s, scene = ex["selection"], ex["scene"]
        _, v, c = s["member"]
        text = f"修复后{TITLES[s['group']]}的片段来自 {s['condition']} 第 {s['draw']} 轮，视频 {v}、片段 {c}，共 {ex['count']} 个可评价偏移点"
        if scene:
            text += f"，局部为第 {scene['frame']} 帧槽位 {scene['slot']} 的关节 {scene['joint']}。"
        else:
            text += "，无符合条件的局部关节。"
        note.append(text)
    if missing:
        note.append("、".join(missing) + "组在两个条件的全部轮次中均无合格片段。")
    if examples:
        note.append(
            "偏移 NME 覆盖片段内全部可评价人工偏移点，含漏检。分差为真实类别得分减其余类别最高分。"
        )
    if any(e["scene"] for e in examples):
        note.append(
            "无原帧，使用同帧原始骨架全景。空心圆与虚线标出偏移前位置和位移。G 为所标关节的归一化误差减少量。"
        )
    return dict(
        zh="片段偏移误差降低后的群体活动预测（合成演示）" if examples else None,
        en="Group activity predictions after a decrease in clip-level offset error (synthetic demonstration)"
        if examples
        else None,
        reference=r"图~\ref{fig:repair-predictions} 对照偏移误差下降片段在三种输入下的预测与真实类别分差。"
        if examples
        else None,
        note="".join(note),
        omitted=data["selection"]["omitted"],
    )


def tex(titles):
    return "\n".join(
        [
            titles["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\providecommand{\ATSRCasePath}{figure.pdf}",
            r"\includegraphics[width=147mm]{\ATSRCasePath}",
            r"\caption{" + titles["zh"] + "}",
            r"\label{fig:repair-predictions}",
            r"\caption*{Figure~\thefigure\quad " + titles["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def margin_scale(examples):
    bound = max(abs(s["margin"]) for ex in examples for s in ex["states"])
    if bound == 0:
        return 1.0
    step = 10 ** (floor(log10(bound)) - 1)
    return ceil(bound / step) * step


def signed(value):
    if value == 0:
        return "0"
    text = f"{value:+.2f}" if 0.01 <= abs(value) < 1e6 else f"{value:+.2e}"
    return text.replace("-", "−")


def transform(groups, size):
    """左上原点，纵轴向下，目标三态共用包围框和等比缩放。"""
    values = np.array([p for group in groups for p in group if p is not None], float)
    need(
        values.ndim == 2 and values.shape[1] == 2 and np.isfinite(values).all(),
        "骨架视野没有有限坐标",
    )
    lo, hi = values.min(0), values.max(0)
    scale = float(np.min(np.asarray(size) / np.maximum(hi - lo, 1.0)))
    center = (hi + lo) * 0.5
    projected = (values - center) * scale
    need(
        np.allclose(projected / scale + center, values, rtol=0, atol=1e-8),
        "像素逆变换失败",
    )
    return dict(
        center_px=center.tolist(), mm_per_px=scale, checked=len(values), y="down"
    )


def project(pose, view, x, y):
    cx, cy = view["center_px"]
    k = view["mm_per_px"]
    return [
        None if p is None else (x + (p[0] - cx) * k, y + (p[1] - cy) * k) for p in pose
    ]


def _skeleton(ax, points, color, wide):
    for i, j in EDGES:
        if points[i] is not None and points[j] is not None:
            ax.plot(
                *zip(points[i], points[j]), lw=0.55 if wide else 0.85, c=color, zorder=2
            )
    visible = [p for p in points if p is not None]
    if visible:
        ax.plot(
            *zip(*visible),
            ls="",
            marker="o",
            ms=0.95 if wide else 2.2,
            mew=0,
            c=color,
            zorder=3,
        )


def _scene(ax, scene, y, prefix):
    from matplotlib.patches import Rectangle

    slot, joint = scene["slot"], scene["joint"]
    poses = scene["skeletons"]
    wide = transform(poses[0], (28, 16))
    local = transform([p[slot] for p in poses], (28, 16))
    for i, pose in enumerate(poses[0]):
        points = project(pose, wide, XS[0], y)
        _skeleton(ax, points, INK if i == slot else GRAY, True)
        if i == slot:
            visible = np.array([p for p in points if p is not None])
            ax.add_patch(
                Rectangle(
                    visible.min(0) - 1.2,
                    *list(np.ptp(visible, axis=0) + 2.4),
                    ec=BLUE,
                    fc="none",
                    lw=0.8,
                )
            )
    marks = []
    for i, (pose, x, shape, color) in enumerate(
        zip(poses, XS[1:], ("o", "D", "^"), (INK, OFF, BLUE), strict=True)
    ):
        projected = project(pose[slot], local, x, y)
        _skeleton(ax, projected, GRAY, False)
        target = projected[joint]
        if i == 1:
            old = project(poses[0][slot], local, x, y)[joint]
            ax.plot(*zip(old, target), lw=0.85, c=OFF, ls=(0, (2, 2)), zorder=4)
            ax.plot(*old, marker="o", ms=5, mfc="white", mec=INK, mew=0.9, zorder=5)
        gid = f"{prefix}-target-{i}"
        ax.plot(
            *target,
            marker=shape,
            ms=5.6,
            mew=0.55,
            mec=color,
            mfc=color,
            zorder=6,
            gid=gid,
        )
        marks.append(
            dict(id=gid, shape=shape, xy_mm=list(target), xy_px=pose[slot][joint])
        )
    return dict(panorama=wide, local=local, marks=marks)


def _fonts():
    from matplotlib import font_manager as fm

    root = os.getenv("ATSR_FONT_DIR")
    if not root or not (Path(root) / "SimHei.ttf").is_file():
        raise FileNotFoundError("请在 ATSR_FONT_DIR 提供 SimHei.ttf")
    paths = {"SimHei": Path(root) / "SimHei.ttf"}
    try:
        paths["Arial"] = Path(
            os.getenv("ATSR_ARIAL") or fm.findfont("Arial", fallback_to_default=False)
        )
        for name, path in paths.items():
            if not path.is_file() or fm.FontProperties(fname=path).get_name() != name:
                raise ValueError(name)
            fm.fontManager.addfont(str(path))
            actual = fm.findfont(name, fallback_to_default=False)
            if sha(actual) != sha(path):
                raise ValueError(f"{name} 解析为其他字体版本")
    except (RuntimeError, OSError, ValueError) as e:
        raise FileNotFoundError(f"核对 ATSR_FONT_DIR 与 ATSR_ARIAL 字体 {e}") from e
    return {name: sha(path) for name, path in paths.items()}


def _draw(root, examples):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    fonts = _fonts()
    height = 7 + len(examples) * 65
    limit = margin_scale(examples)
    audit = dict(
        fonts=fonts,
        matplotlib=mpl.__version__,
        width_mm=WIDTH,
        height_mm=height,
        limits=[-limit, limit],
        texts={},
        scenes=[],
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.case20.v1",
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
        ax.axis("off")

        def label(x, y, s, *, size=8.5, align="center", color=INK):
            gid = f"read-{len(audit['texts'])}"
            audit["texts"][gid] = s
            ax.text(x, y, s, fontsize=size, ha=align, va="center", color=color, gid=gid)

        for x, name in zip(XS, ("全景定位", "原始观测", "受扰输入", "AT-SR 修复后")):
            label(x, 3.5, name, size=9)
        for row, ex in enumerate(examples):
            y = 7 + 65 * row
            s, scene = ex["selection"], ex["scene"]
            group = s["group"]
            ax.add_patch(Rectangle((0.4, y), WIDTH - 0.8, 6.7, fc="#EAF2F9", ec="none"))
            panel = f"({chr(97 + row)})  " if len(examples) > 1 else ""
            label(
                2,
                y + 3.35,
                panel
                + TITLES[group]
                + f"    {s['condition']} 第 {s['draw']} 轮    真实类 "
                + LABELS[ex["states"][0]["label"]],
                align="left",
                size=9,
            )
            label(
                145,
                y + 3.35,
                f"偏移 NME  {ex['before']:.3f} → {ex['after']:.3f}    n = {ex['count']}",
                align="right",
            )
            for x in XS:
                ax.add_patch(
                    Rectangle(
                        (x - 17.5, y + 8),
                        35,
                        22,
                        fc="#F6F8FB",
                        ec="#C5D3DD",
                        lw=0.4,
                        zorder=0,
                    )
                )
            if scene:
                audit["scenes"].append(_scene(ax, scene, y + 19, group))
                label(
                    XS[0],
                    y + 11,
                    f"槽位 {scene['slot']}   关节 {scene['joint']}",
                    size=8,
                )
                label(XS[0], y + 27, f"帧 {scene['frame']}", size=8)
                label(XS[0], y + 42, f"G = {scene['gain']:.4g}", color=BLUE)
            else:
                label(73.5, y + 19, "无合格的局部关节", color=GRAY)
            _, video, clip = s["member"]
            label(XS[0], y + 34.5, f"视频 {video}   片段 {clip}")
            label(XS[0], y + 50, "真实类别分差", color=GRAY)
            label(XS[0], y + 58, "合成演示", color=BLUE, size=9)
            for x, state in zip(XS[1:], ex["states"], strict=True):
                label(x, y + 34.5, "预测  " + LABELS[state["prediction"]])
                label(x, y + 39, "竞争  " + LABELS[state["competitor"]], color=GRAY)
                margin = state["margin"]
                width = 13.5 * margin / limit
                color = BLUE if margin >= 0 else OFF
                label(x, y + 45, signed(margin), size=9, color=color)
                ax.plot([x - 13.5, x + 13.5], [y + 51] * 2, c="#B0BFCC", lw=0.6)
                ax.add_patch(
                    Rectangle((x, y + 49.75), width, 2.5, fc=color, ec="none", zorder=3)
                )
                ax.plot([x, x], [y + 48.5, y + 53.5], lw=0.65, c=INK, zorder=4)
                for j in (-1, 0, 1):
                    label(
                        x + 11.8 * j,
                        y + 57.5,
                        f"{j * limit:.6g}".replace("-", "−"),
                        size=8,
                        color=GRAY,
                    )
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts]
        for i, b in enumerate(boxes):
            need(
                fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max),
                f"图 20 文字超界 {i}",
            )
            need(not any(b.overlaps(prev) for prev in boxes[:i]), f"图 20 文字重叠 {i}")
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "preview.png", dpi=230)
    return audit


def check_svg(path, audit):
    """从导出 SVG 回读文本、目标点和画布，坐标单位为 PDF 点。"""
    root = ET.parse(path).getroot()
    items = {e.get("id"): e for e in root.iter() if e.get("id")}
    for k, s in audit["texts"].items():
        need("".join(items[k].itertext()).strip() == s, f"SVG 读数不符 {k}")
    for scene in audit["scenes"]:
        for m in scene["marks"]:
            node = items[m["id"]].find(".//{*}use")
            need(node is not None, "缺少目标标记")
            value = np.array([float(node.get(k)) for k in ("x", "y")])
            need(
                np.allclose(value, np.array(m["xy_mm"]) * 72 / 25.4, atol=1e-4, rtol=0),
                f"SVG 关节标记错位 {m['id']}",
            )
    need(
        abs(float(root.get("width").removesuffix("pt")) * 25.4 / 72 - WIDTH) < 1e-4,
        "SVG 宽度错误",
    )


def publish(root, data):
    need(
        data["mode"] == "synthetic-Verify"
        and data.get("formal", False) is False
        and data["formal_eligible"] is False
        and data["schema"] == SCHEMA
        and fp(data["rules"]) == data["rules_sha256"] == fp(policy()),
        "仅接受本版合成演示规则",
    )
    titles = caption(data)
    save(root / "caption.json", titles)
    examples = data["examples"]
    if examples:
        audit = _draw(root, examples)
        check_svg(root / "figure.svg", audit)
        (root / "figure.tex").write_text(tex(titles), encoding="utf-8")
        save(root / "visible.json", audit)
    return dict(
        examples=len(examples),
        omitted=titles["omitted"],
        automatic="svg-checked" if examples else "omitted-no-eligible-clips",
        template="not_run",
        printing="not_run",
    )


def _verify_detail(data):
    """检查可重画明细中的选择、分差及标记与来源引用。"""
    selected = select(data["rounds"], data["roster"], data["assignment"])
    need(fp(selected) == fp(data["selection"]), "图 20 选例顺序或省略项不符")
    for chosen, ex in zip(selected["chosen"], data["examples"], strict=True):
        need(fp(chosen) == fp(ex["selection"]), "图 20 入选片段错位")
        row = data["rounds"][chosen["round_index"]]
        t = row["templates"][chosen["template"]]
        stats = t["nme_off"]
        need(
            all(
                ex[k] == stats[k]
                for k in ("before", "after", "delta", "count", "total", "invalid_scale")
            ),
            "图 20 片段误差错位",
        )
        for case, piece, state in zip(
            t["cases"], row["states"], ex["states"], strict=True
        ):
            scores = data["cases"][case]["scores"]
            expected = member(case, scores, data["labels"][chosen["index"]])
            need(
                fp(dict(**expected, piece=piece, scores=scores)) == fp(state),
                "三态得分或类别不符",
            )
        scene = ex["scene"]
        if chosen["point_index"] is None:
            need(scene is None, "无合格局部点时不能标注")
            continue
        point = stats["points"][chosen["point_index"]]
        slot, joint, frame = point["point"]
        need(
            [scene["slot"], scene["joint"], scene["window_frame"]]
            == [slot, joint, frame]
            and scene["gain"] == point["gain"]
            and scene["frame"] == point["frame"] + chosen["member"][2] - t["anchor"]
            and all(
                pose[slot][joint] == point[k]
                for pose, k in zip(
                    scene["skeletons"], ("reference", "xin", "xrep"), strict=True
                )
            ),
            "同帧定位或目标关节错位",
        )


def redraw(target, detail, digest):
    """从独立保管的 detail 摘要重画。目标必须是新目录。"""
    data = document(detail, digest)
    _verify_detail(data)
    target.mkdir()
    return publish(target, data)
