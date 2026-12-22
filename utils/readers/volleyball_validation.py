"""V07 仅在验封后的评分端按验证片段键取群体活动列。"""

import re

from utils.io import need
from .volleyball_roster import VIDEOS, activity


def fields(raw, video, anchors):
    need(
        type(video) is int
        and video in VIDEOS["validation"]
        and anchors
        and all(type(k) is int and k >= 0 for k in anchors)
        and len(anchors) == len(set(anchors)),
        "Invalid validation keys",
    )
    result = {}
    # 在字节上定位目标键。禁止跨行匹配第二列或解码整条标注。
    for anchor in anchors:
        name = f"validation/{video}-{anchor}"
        pattern = (
            rb"(?:\A|(?<=[\r\n]))[ \t]*"
            + str(anchor).encode("ascii")
            + rb"\.jpg(?=[ \t\r\n]|\Z)"
        )
        hits = list(re.finditer(pattern, raw))
        need(len(hits) == 1, f"{name}: absent or repeated key")
        token = re.compile(rb"[ \t]+([^ \t\r\n]+)").match(raw, hits[0].end())
        if token is None or not token[1].isascii():
            raise ValueError(f"{name}: invalid group activity")
        field = token[1].decode("ascii")
        start, stop = token.span(1)
        result[anchor] = dict(
            video=video,
            anchor=anchor,
            start=start,
            stop=stop,
            field=field,
            target=activity("validation", video, anchor, f"{anchor}.jpg {field}"),
        )
    return result
