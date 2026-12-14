"""CLI 运行日志。阶段在实际计算点发出，库调用默认静默。"""

from argparse import ArgumentTypeError
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import os
import sys
from zoneinfo import ZoneInfo

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.text import Text

current = ContextVar("atsr_terminal", default=None)
_ZONE = ZoneInfo("Asia/Shanghai")
_JOINTS = dict(
    zip(
        "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow "
        "left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split(),
        "鼻尖 左眼 右眼 左耳 右耳 左肩 右肩 左肘 右肘 左腕 右腕 左髋 右髋 左膝 右膝 左踝 右踝".split(),
        strict=True,
    )
)


def add_options(parser):
    def count(value):
        if value == "all":
            return None
        if not value.isascii() or not value.isdecimal():
            raise ArgumentTypeError("请输入非负整数或 all")
        return int(value)

    parser.add_argument(
        "--log-points",
        type=count,
        default=2,
        metavar="N|all",
        help="每片段每种处置最多展示多少行坐标，默认 2，all 展示全部",
    )
    parser.add_argument("--quiet", action="store_true", help="关闭组件日志，保留命令结果")


@contextmanager
def terminal(args, *, console=None):
    if console is None and not args.quiet:
        # 输出重定向到日志文件时无终端列宽，给坐标和八类分数留出空间。
        width = None if sys.stderr.isatty() or "COLUMNS" in os.environ else 136
        console = Console(stderr=True, highlight=False, width=width)
    trace = None if args.quiet else FlowLog(console, args.log_points)
    token = current.set(trace)
    try:
        yield trace
    finally:
        current.reset(token)


def quantity(value, color):
    return Text(str(value), style=color)


def point(xy, color):
    return quantity(f"({xy[0]:.2f}, {xy[1]:.2f})", color)


class FlowLog:
    def __init__(self, console, limit):
        self.console = console
        self.limit = limit
        self.frames = self.persons = None
        self.names = ()

    def event(self, stage, message, *details):
        grid = Table.grid(padding=(0, 1), expand=False)
        grid.add_column(no_wrap=True)
        grid.add_column(min_width=10, max_width=20, overflow="fold")
        grid.add_column(overflow="fold")
        time = datetime.now(_ZONE).strftime("%H:%M:%S.%f")[:-3]
        grid.add_row(Text(time, style="dim"), Text(stage, style="bold cyan"), Text(str(message)))
        for line in details:
            grid.add_row("", "", line if isinstance(line, Text) else Text(str(line)))
        self.console.print(grid)

    def configuration(self, exp):
        self.event(
            "配置",
            f"{exp.dataset['adapter']} · {exp.spec['split']} · {exp.repair['name']} {exp.repair['version']}",
            "识别器  " + (", ".join(m["id"] for m in exp.models) or "仅坐标"),
        )
        for cond in exp.spec["conditions"]:
            if "replay" in cond:
                description = f"绑定归档输入 {len(cond['replay'])} 份"
            else:
                rule = {k: v for k, v in cond.items() if k != "id"}
                if "pair_group" in cond:
                    rule["group_rule"] = exp.spec["pair_groups"][cond["pair_group"]]
                description = str(rule)
            self.event("条件", cond["id"], description)

    def window(self, title, frames=None, persons=None, names=None):
        self.frames, self.persons = frames, persons
        self.names = tuple(_JOINTS) if names is None else names
        self.console.rule(Text(title, style="bold"), align="left", style="dim cyan")

    def frame(self, t):
        return t if self.frames is None else self.frames[t]

    def location(self, t, p, j):
        person = p if self.persons is None else self.persons[p]
        name = self.names[j] if j < len(self.names) else str(j)
        label = "窗口帧" if self.frames is None else "源帧"
        return f"{label} {self.frame(t)} · 槽 {person} · {_JOINTS.get(name, name)}  "

    def take(self, indices):
        return indices if self.limit is None else indices[: self.limit]

    def display_count(self, n):
        return str(n) if self.limit is None or n <= self.limit else f"{n}（列出 {self.limit}）"

    def read(self, xy, valid, occupied, ball, symbol):
        info = []
        positions = np.argwhere(valid.any(axis=2))
        if len(positions) and self.limit != 0:
            t, p = positions[0]
            person = p if self.persons is None else self.persons[p]
            info.append(
                f"{'窗口帧' if self.frames is None else '源帧'} {self.frame(t)} · 槽 {person} · 关节坐标 (x, y)"
            )
            parts = []
            for j in range(xy.shape[2]):
                name = self.names[j] if j < len(self.names) else str(j)
                value = point(xy[t, p, j], "cyan") if valid[t, p, j] else quantity("缺失", "magenta")
                parts.append(Text.assemble(_JOINTS.get(name, name) + " ", value))
            info.extend(Text("    ").join(parts[k : k + 3]) for k in range(0, len(parts), 3))
            if ball is not None:
                info.append(Text.assemble("同帧球坐标 ", point(ball[t], "yellow")))
        self.event(
            "读取",
            f"{symbol} {xy.shape} / {xy.dtype}   有效观测 {valid.sum()}   有人槽位 {occupied.sum()}",
            *info,
        )

    def injection(self, name, clip, record):
        details = []
        for mask, label, color in (
            (record.missing, "人工缺失", "magenta"),
            (record.offset, "人工偏移", "yellow"),
        ):
            for t, p, j in self.take(np.argwhere(mask)):
                after = quantity("缺失", color) if label == "人工缺失" else point(record.xy[t, p, j], color)
                details.append(
                    Text.assemble(
                        self.location(t, p, j), label + "  ", point(clip.xy[t, p, j], "cyan"), " → ", after
                    )
                )
        self.event(
            "输入构造",
            f"{name}   X_clean → X_in   人工缺失 {self.display_count(record.missing.sum())}   "
            f"人工偏移 {self.display_count(record.offset.sum())}",
            *details,
        )

    def pad(self, pad):
        details = []
        for c, p, j in self.take(np.argwhere(pad.alarm)):
            t = pad.frames[c]
            details.append(
                Text.assemble(
                    self.location(t, p, j),
                    point(pad.raw[t, p, j], "cyan"),
                    f"   分数 {pad.score[c, p, j]:.4f} > 阈值 {pad.threshold(j):.4f}",
                )
            )
        self.event(
            "PAD",
            f"X_in → X_tmp   {pad.reject_reason}   显式缺失 {pad.explicit_missing.sum()}   "
            f"临时填补 {pad.filled.sum()}   可判定 {pad.can.sum()}   局部峰值 {pad.peak.sum()}   "
            f"报警 {self.display_count(pad.alarm.sum())}",
            *details,
        )

    def offsets(self, rows, selected, after, changed):
        details = []
        available = rows["available"]
        for mask, label in (
            (selected, "接受"),
            (available & ~selected, "保留原坐标"),
            (~available, "无候选"),
        ):
            for k in self.take(np.flatnonzero(mask)):
                _, t, p, j = rows["idx"][k]
                candidate = point(rows["candidate_xy"][k], "blue") if available[k] else quantity("—", "dim")
                details.append(
                    Text.assemble(
                        self.location(t, p, j),
                        point(rows["observed_xy"][k], "cyan"),
                        " → ",
                        candidate,
                        " → ",
                        point(after[t, p, j], "green" if selected[k] else "white"),
                        "   " + label,
                    )
                )
        self.event(
            "SOR",
            f"X_in → X_off   有效候选 {available.sum()}   超跨度回退 {rows['fallback_used'].sum()}   "
            f"接受 {selected.sum()}   实际改动 {changed.sum()}",
            "输入坐标 → 候选坐标 → 最终坐标",
            *details,
        )

    def missing(self, result):
        details = []
        for written in (True, False):
            for k in self.take(np.flatnonzero(result["written"] == written)):
                _, t, p, j = result["idx"][k]
                ends = [
                    str(self.frame(v)) if v >= 0 else "—" for v in (result["left"][k], result["right"][k])
                ]
                final = (
                    point(result["coordinates"][t, p, j], "green")
                    if written
                    else quantity("仍缺失", "magenta")
                )
                details.append(
                    Text.assemble(self.location(t, p, j), f"端点 {' / '.join(ends)}   缺失 → ", final)
                )
        self.event(
            "OFMR",
            f"X_off → X_rep   恢复 {result['written'].sum()}   剩余缺失 {result['M_remain'].sum()}",
            *details,
        )

    def features(self, stage, names, values, ball, remaining=None):
        desc = "    ".join(f"{k} {v.shape}" for k, v in zip(names, values, strict=True))
        self.event(
            stage,
            desc,
            f"球轨迹 {ball.shape}" + (f"   RMFM 剩余缺失 {remaining.sum()}" if remaining is not None else ""),
        )

    def prediction(self, name, classes, logits):
        pairs = [f"{k:<11} {v:>10.5f}" for k, v in zip(classes, logits, strict=True)]
        self.event(
            name,
            f"预测 {classes[int(logits.argmax())]}   {len(classes)} 类原始分数",
            *("     ".join(pairs[i : i + 2]) for i in range(0, len(pairs), 2)),
        )
