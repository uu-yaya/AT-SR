"""仅依赖标准库及 PyMuPDF。核对校样页面，不能代替人工检查或纸质打印。"""

import json
from pathlib import Path
import re
import sys


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def compact(s):
    return "".join(s.split())


def load(path):
    return json.loads(path.read_bytes())


def region(page):
    return [
        s
        for b in page.get_text("dict")["blocks"]
        for row in b.get("lines", [])
        for s in row["spans"]
        if compact(s["text"])
    ]


def font_check(spans, figure):
    fonts = set()
    for s in spans:
        font = s["font"]
        size = s["size"]
        good = ("SimHei", "Arial") if figure else ("SimSun", "TimesNewRoman")
        check(
            font.startswith(good)
            and (7.95 <= size <= 11.1 if figure else abs(size - 9) < 0.1),
            f"字体或字号错误 {font} {size}",
        )
        fonts.add((font, round(size, 2)))
    check(fonts, "没有可核的文字")
    return sorted(fonts)


def check_matrix(folder, page):
    """独立 PDF 内逐格追踪文字的物理位置，另查标题、颜色图例与识别率。"""
    stages = load(folder / "cells.json")["stages"]
    words = page.get_text("words")
    text = compact(page.get_text())
    total = 0
    for name, left, title in zip(
        ("clean", "raw", "full"),
        (16.4, 59.9, 103.4),
        ("(a) Clean-Ref", "(b) Unrepaired", "(c) AT-SR"),
        strict=True,
    ):
        row = stages[name]
        for s in [title, row["mca"], row["mpca"], row["focus"]]:
            check(s is None or compact(s) in text, "矩阵页缺读数 " + str(s))
        for i, cells in enumerate(row["labels"]):
            for j, shown in enumerate(cells):
                x = (left + (j + 0.5) * 5.2) * 72 / 25.4
                y = (13.9 + (i + 0.5) * 5.2) * 72 / 25.4
                found = [
                    s
                    for u, v, r, b, s, *_ in words
                    if abs((u + r) / 2 - x) < 0.75 and abs((v + b) / 2 - y) < 1.5
                ]
                check(found == [shown], f"{name}/{i}/{j} PDF 格内读数错误 {found}")
                total += 1
    check("行占比0%25%50%75%100%" in text, "色标缺标签")
    return total


def check_figure(folder, box, proof_text):
    import pymupdf

    with pymupdf.open(folder / "figure.pdf") as doc:
        check(len(doc) == 1, "图件不是单页")
        p = doc[0]
        check(
            abs(p.rect.width - box.width) < 0.05
            and abs(p.rect.height - box.height) < 0.05,
            "插入图被缩放或裁切",
        )
        text = compact(p.get_text())
        check("合成演示" in text and text in proof_text, "独立图与模板图文字不一致")
        result = dict(fonts=font_check(region(p), True))
        if folder.name == "confusion-c5":
            result["cells"] = check_matrix(folder, p)
        if folder.name == "repair-predictions":
            labels = load(folder / "visible.json")["texts"]
            expected = "".join(compact(labels[f"read-{i}"]) for i in range(len(labels)))
            check(expected == text, "案例预测、三态标记或读数不符")
            result["readings"] = len(labels)
        return text, result


def table_text(path):
    lines = path.read_text().splitlines()
    rows = lines[lines.index(r"\toprule") + 1 : lines.index(r"\bottomrule")]
    raw = "".join(s for s in rows if s != r"\midrule")
    return compact(raw.replace("~", "").replace("&", "").replace("\\", ""))


def page_check(root, item, page, part):
    kind = item["kind"]
    figure = kind == "figure"
    folder = root / item["id"]
    cap = load(folder / "caption.json")
    text = compact(page.get_text())
    number = str(item["number"])
    reference = (
        compact(cap["reference"].replace(r"~\ref{" + item["label"] + "}", number))
        if not part
        else ""
    )
    title = compact(
        ("图" if figure else "表")
        + number
        + ("（续）" if part else "")
        + cap["zh"]
        + kind.title()
        + number
        + ("(continued)" if part else "")
        + cap["en"]
    )
    note = compact("注" + cap["note"])
    objects = page.get_drawings()
    box = objects[0]["rect"]
    check(
        abs(box.width * 25.4 / 72 - 147) < 0.03
        and abs(box.x0 + box.x1 - page.rect.width) < 0.1,
        "实际版宽或居中位置错误",
    )
    spans = region(page)
    if figure:
        object_text, result = check_figure(folder, box, text)
        embedded = [s for s in spans if box.y0 < s["origin"][1] < box.y1]
        result["embedded_fonts"] = font_check(embedded, True)
        selected = [
            s
            for s in spans
            if s["origin"][1] > box.y1 and s["origin"][1] < page.rect.height - 60
        ]
        expected = reference + object_text + title + note
    else:
        check(
            len(objects) == 3
            and all(abs(r["rect"].width - box.width) < 0.05 for r in objects),
            "三线表宽度不一致",
        )
        object_text = table_text(folder / item["parts"][part])
        first = page.search_for("表" + number)
        check(first, "表格编号缺失")
        # 首引在题注前，同表续页没有新的正文首引。
        start = first[-1].y0 - 1
        selected = [s for s in spans if start < s["origin"][1] < page.rect.height - 60]
        result = dict(lines=3)
        expected = reference + title + object_text + note
    check(
        text == expected + str(page.number + 1),
        f"{item['id']} 页 {page.number + 1} 首引、编号、题注或实际读数不一致",
    )
    check(
        all(
            86 < s["bbox"][0] and s["bbox"][2] < page.rect.width - 86 for s in selected
        ),
        "文字越出版心",
    )
    result.update(
        text_fonts=font_check(selected, False),
        id=item["id"],
        page=page.number + 1,
        number=item["number"],
        continued=bool(part),
        width_mm=round(box.width * 25.4 / 72, 3),
    )
    return result


def audit(root):
    import pymupdf

    check(pymupdf.VersionBind == "1.26.6", "需要 PyMuPDF 1.26.6")
    plan = load(root / "layout.json")
    dest = root / "proof"
    aux = (dest / "proof.aux").read_text()
    seen = re.findall(r"\\newlabel\{((?:fig|tab):[^}]+)\}\{\{(\d+)\}\{(\d+)\}", aux)
    expected = [
        (r["label"], str(r["number"]), str(r["pages"][0]))
        for r in plan["items"]
        if r["pages"]
    ]
    check(seen == expected, "编号、物理页或省略项残留标签不符")
    reports = []
    with pymupdf.open(dest / "proof.pdf") as doc:
        check(len(doc) == plan["pages"], "物理页数不符")
        for item in plan["items"]:
            for part, n in enumerate(item["pages"]):
                page = doc[n - 1]
                reports.append(page_check(root, item, page, part))
                for name, space in (("color", pymupdf.csRGB), ("gray", pymupdf.csGRAY)):
                    page.get_pixmap(dpi=144, colorspace=space).save(
                        dest / f"page-{n}-{name}.png"
                    )
    result = dict(pymupdf=pymupdf.VersionBind, pages=reports)
    (dest / "readings.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
