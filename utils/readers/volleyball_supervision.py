"""按给定训练帧键定位群体活动。未选中行和个人动作列不解码。"""

import re

from utils.io import need
from .volleyball_roster import VIDEOS, activity


def fields(raw, video, anchors):
    need(
        type(video) is int
        and video in VIDEOS["train"]
        and anchors
        and all(type(a) is int and a >= 0 for a in anchors)
        and len(set(anchors)) == len(anchors),
        "Invalid training label keys",
    )
    found = {}
    for anchor in anchors:
        # 全文件只用于核对来源摘要及锚帧键是否唯一。不能跨换行寻找第二列。
        pattern = (
            rb"(?:\A|(?<=[\r\n]))[ \t]*"
            + str(anchor).encode("ascii")
            + rb"\.jpg(?=[ \t\r\n]|\Z)"
        )
        matches = re.finditer(pattern, raw)
        match = next(matches, None)
        name = f"train/{video}-{anchor}"
        if match is None or next(matches, None) is not None:
            raise ValueError(f"{name}: missing or duplicate annotation key")
        token = re.compile(rb"[ \t]+([^ \t\r\n]+)").match(raw, match.end())
        if token is None or not token[1].isascii():
            raise ValueError(f"{name}: invalid group field")
        field = token[1].decode("ascii")
        start, stop = token.span(1)
        found[anchor] = dict(
            video=video,
            anchor=anchor,
            start=start,
            stop=stop,
            field=field,
            target=activity("train", video, anchor, f"{anchor}.jpg {field}"),
        )
    return found
