"""逐批记录独立计时窗。无设备或模型依赖，演练只传递合成成员标识。"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from statistics import mean, stdev

from utils.io import need
from ..inputs.build import fingerprint as fp

STEPS = ("repair", "feature_and_mask", "inference")
WINDOWS = {k + "_ms": (k,) for k in STEPS} | {"end_to_end_ms": STEPS}
BOUNDARIES = {
    "repair_ms": ["in_memory_perturbed_input", "final_pose_and_remaining_mask"],
    "feature_and_mask_ms": ["final_pose_mask_and_ball", "four_masked_branches"],
    "inference_ms": ["four_masked_branches", "prediction_ready"],
    "end_to_end_ms": ["in_memory_perturbed_input", "prediction_ready"],
}


@dataclass(frozen=True)
class Batch:
    piece: str
    draw: int
    input_id: str
    index: int
    members: tuple[str, ...]
    padding: int

    def origins(self, integrated):
        """两遍使用不同调用身份。补齐位置保留在调用内，不登记为新片段。"""
        prefix = f"{self.piece}/{'full' if integrated else 'split'}/"
        return tuple(prefix + token for token in self.members) + tuple(
            prefix + f"pad/{self.index}/{i}" for i in range(self.padding)
        )


def batches(plan):
    size = plan["batch_size"]
    need(type(size) is int and size > 0, "Invalid batch size")
    seen = set()
    for row in plan["rounds"]:
        draw, members = row["draw"], row["members"]
        need(draw not in seen, "Repeated draw")
        seen.add(draw)
        need(members and len(set(members)) == len(members), f"Bad roster in {draw}")
        for start in range(0, len(members), size):
            chunk = tuple(members[start : start + size])
            yield Batch(
                row["piece"],
                draw,
                row["input_id"],
                start // size,
                chunk,
                size - len(chunk),
            )
    need(seen, "Missing rounds")


def _check_owners(owners, batch, integrated, step):
    expected = batch.origins(integrated)
    where = f"{batch.piece} batch {batch.index} {step}"
    need(len(owners) == len(expected), f"{where}: missing or extra outputs")
    for slot, (owner, token) in enumerate(zip(owners, expected)):
        need(
            type(owner) is str and owner == token,
            f"{where} slot {slot}: reused or wrong output owner",
        )


def capture(plan, *, clock_ns, synchronize, prepare, perform):
    """prepare 在窗外准备本批内存输入。perform 返回下步输入及各输出的实际来源。"""
    rows = []
    for batch in batches(plan):
        timers = []
        for metric, steps in WINDOWS.items():
            integrated = metric == "end_to_end_ms"
            if integrated or metric == "repair_ms":
                value = prepare(batch, integrated)
            trace = []
            before = synchronize(batch, metric, "before")
            need(before is True, f"{batch.piece} {metric}: missing start sync")
            start = clock_ns()
            for step in steps:
                value, origins = perform(batch, integrated, step, value)
                # 回调可在下一步复用同一个列表。立即固定本次返回值，逐项比对放在窗外。
                need(
                    type(origins) in (list, tuple),
                    f"{batch.piece} {step}: expected owners sequence",
                )
                trace.append((step, tuple(origins)))
            after = synchronize(batch, metric, "after")
            end = clock_ns()
            need(after is True, f"{batch.piece} {metric}: missing end sync")
            operations = []
            for step, origins in trace:
                _check_owners(origins, batch, integrated, step)
                operations.append(dict(step=step, owners=list(origins)))
            timers.append(
                dict(
                    metric=metric,
                    method="independent_clock",
                    sync_before=before,
                    start_ns=start,
                    operations=operations,
                    sync_after=after,
                    end_ns=end,
                )
            )
        rows.append(dict(batch=asdict(batch), timers=timers))
    return rows


def _window(timer, metric, steps, batch, previous):
    where = f"{batch.piece} batch {batch.index} {metric}"
    need(
        type(timer) is dict
        and set(timer)
        == {
            "metric",
            "method",
            "sync_before",
            "start_ns",
            "operations",
            "sync_after",
            "end_ns",
        }
        and timer["metric"] == metric
        and timer["method"] == "independent_clock"
        and timer["sync_before"] is True
        and timer["sync_after"] is True,
        f"{where}: missing independent window or synchronization",
    )
    start, end = timer["start_ns"], timer["end_ns"]
    need(
        type(start) is int and type(end) is int and previous <= start <= end < 2**63,
        f"{where}: invalid or overlapping clock readings",
    )
    operations = timer["operations"]
    need(type(operations) is list, f"{where}: expected operations array")
    need(len(operations) == len(steps), f"{where}: wrong operation count")
    for op, step in zip(operations, steps):
        need(
            type(op) is dict and set(op) == {"step", "owners"} and op["step"] == step,
            f"{where}: expected {step}",
        )
        need(type(op["owners"]) is list, f"{where} {step}: expected owners array")
        _check_owners(op["owners"], batch, metric == "end_to_end_ms", step)
    return end


def summarize(plan, rows):
    """只以逐批读数为分子，逐轮有效成员数为分母，轮间等权。"""
    need(type(rows) is list, "Expected batches array")
    previous = 0
    rounds = []
    for i, batch in enumerate(batches(plan)):
        where = f"{batch.piece} batch {batch.index}"
        need(i < len(rows), f"{where}: missing batch")
        record = rows[i]
        need(
            type(record) is dict
            and set(record) == {"batch", "timers"}
            and fp(record["batch"]) == fp(asdict(batch)),
            f"{where}: wrong members, draw, input or padding",
        )
        if batch.index == 0:
            rounds.append(
                dict(
                    piece=batch.piece,
                    draw=batch.draw,
                    n=0,
                    batches=0,
                    padding=0,
                    total_ns=dict.fromkeys(WINDOWS, 0),
                )
            )
        row = rounds[-1]
        row["n"] += len(batch.members)
        row["batches"] += 1
        row["padding"] += batch.padding
        row["last_batch"] = dict(real=len(batch.members), padding=batch.padding)
        timers = record["timers"]
        need(type(timers) is list, f"{where}: expected timers array")
        need(len(timers) == len(WINDOWS), f"{where}: need four windows")
        for timer, (metric, steps) in zip(timers, WINDOWS.items()):
            previous = _window(timer, metric, steps, batch, previous)
            row["total_ns"][metric] += previous - timer["start_ns"]
    need(len(rows) == sum(r["batches"] for r in rounds), "Extra batches")
    for row in rounds:
        row["per_clip_ms"] = {
            k: ns / (row["n"] * 1_000_000) for k, ns in row["total_ns"].items()
        }
    summary = {}
    for k in WINDOWS:
        values = [r["per_clip_ms"][k] for r in rounds]
        summary[k] = dict(
            mean=mean(values),
            sd=stdev(values) if len(values) > 1 else None,
            n=len(values),
        )
    return dict(rounds=rounds, per_clip_ms=summary)


class SyntheticClock:
    """固定事件脚本。每个实际位置和补齐位置消耗相同虚拟刻度。"""

    ns = 0

    def read(self):
        return self.ns

    def synchronize(self, batch, metric, side):
        # 开窗前消耗的刻度不纳入耗时，末次同步必须计入。
        self.ns += 1000 if side == "before" else 500
        return True

    def perform(self, batch, integrated, step, value):
        width = len(batch.members) + batch.padding
        self.ns += width * 10_000 * batch.draw * (1 + STEPS.index(step))
        return value, value


def _header(plan):
    return dict(
        schema="atsr.synthetic.timing.events.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        measured=False,
        plan_sha256=fp(plan),
        policy=dict(
            hardware="virtual",
            backend="synthetic-clock",
            version=1,
            precision="integer ns, no tensors",
            transfer="in-memory tokens only",
            batch_size=plan["batch_size"],
            concurrency=1,
            warmup=0,
            synchronization="before start and before stop, every window",
            cache="no cross-clip or cross-pass reuse",
            excluded=["file_io", "scoring", "plotting"],
            boundaries=deepcopy(BOUNDARIES),
        ),
    )


def simulate(plan):
    clock = SyntheticClock()
    rows = capture(
        plan,
        clock_ns=clock.read,
        synchronize=clock.synchronize,
        prepare=lambda batch, integrated: batch.origins(integrated),
        perform=clock.perform,
    )
    return dict(**_header(plan), batches=rows)


def verify(plan, events):
    """对外只接收本版合成事件，不将任意外部时长或分段之和提升为实测。"""
    need(type(events) is dict, "Expected timing events object")
    header = {k: v for k, v in events.items() if k != "batches"}
    need(
        fp(header) == fp(_header(plan)), "Different synthetic timing protocol or source"
    )
    rows = events["batches"]
    result = summarize(plan, rows)
    # 按脚本独立核对两个读数。全程只有一次末端同步，分段之和有三次。
    clock = 0
    for item in rows:
        batch = item["batch"]
        unit = plan["batch_size"] * 10_000 * batch["draw"]
        for timer, weight in zip(item["timers"], (1, 2, 3, 6), strict=True):
            start = clock + 1000
            clock = start + unit * weight + 500
            need(
                (timer["start_ns"], timer["end_ns"]) == (start, clock),
                f"{batch['piece']} batch {batch['index']} {timer['metric']}: "
                "unexpected synthetic clock reading",
            )
    return dict(**header, **result)
