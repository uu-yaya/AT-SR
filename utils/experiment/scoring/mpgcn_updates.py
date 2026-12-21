"""V05 只读复算。用保存的原始梯度和 SGD 公式核更新，不调用前向或反向。"""

import torch

from utils.io import need
from utils.readers.volleyball_roster import activity

from .. import mpgcn_updates as fmt
from ..inputs import mpgcn_fixed, mpgcn_supervision
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_json
from ..predict import mpgcn_direct as direct
from ..predict.mpgcn_schedule import optimizer_for, plan


def equal(actual, expected, name):
    fmt.finite(actual, name)
    need(
        actual.dtype == expected.dtype and torch.equal(actual, expected),
        f"Mismatch: {name}",
    )


def metadata(data, expected, tensors):
    need(
        set(data) == set(expected) | set(tensors)
        and fingerprint({k: data[k] for k in expected}) == fingerprint(expected),
        f"Wrong fields or identity at step {expected['step']}",
    )


def check_loss(trace, y):
    scores = trace["logits"]
    losses = trace["losses"]
    fmt.finite(scores, "logits")
    fmt.finite(losses, "per-member losses")
    need(
        scores.dtype == losses.dtype == torch.float32
        and scores.shape == (16, 8)
        and losses.shape == (16,)
        and type(trace["loss"]) is float,
        "Invalid training output",
    )
    logits = scores.double()
    expected = torch.logsumexp(logits, dim=1) - logits[torch.arange(16), y]
    need(
        torch.allclose(losses.double(), expected, rtol=1e-6, atol=1e-6)
        and abs(trace["loss"] - expected.mean().item())
        <= 1e-6 * max(1, expected.mean().item()),
        "Cross entropy differs from stored logits and targets",
    )


def check_update(net, old, gradients, new, lr, group):
    params = dict(net.named_parameters())
    expected = {k for k, p in params.items() if p.requires_grad}
    need(set(gradients) == expected, "Raw gradient names differ")
    state, previous = new["optimizer"]["state"], old["optimizer"]["state"]
    need(
        set(state) == {i for i, key in enumerate(params) if key in expected},
        "Momentum parameter identities differ",
    )
    changed = 0
    for i, name in enumerate(params):
        before = old["model"][name]
        after = new["model"][name]
        if name not in expected:
            equal(after, before, name)
            continue
        grad = gradients[name]
        fmt.finite(grad, name)
        need(
            grad.shape == before.shape and grad.dtype == before.dtype,
            f"Invalid gradient {name}",
        )
        direction = grad.add(before, alpha=group["weight_decay"])
        momentum = direction
        if previous:
            momentum = (
                previous[i]["momentum_buffer"].mul(group["momentum"]).add_(direction)
            )
        need(set(state[i]) == {"momentum_buffer"}, f"Wrong SGD state {name}")
        equal(state[i]["momentum_buffer"], momentum, "momentum " + name)
        update = direction.add(momentum, alpha=group["momentum"])
        equal(after, before.add(update, alpha=-lr), "parameter " + name)
        changed += int(not torch.equal(after, before))
    return changed


def audit(net, identity, x, y, read):
    fmt.check_batch(x, y)
    opt, clock = optimizer_for(net.parameters())
    settings = plan()
    group = opt.state_dict()["param_groups"][0]
    need(
        group["nesterov"]
        and group["momentum"] == 0.9
        and group["weight_decay"] == 0.0002,
        "Unexpected SGD configuration",
    )
    params = dict(net.named_parameters())
    buffers = dict(net.named_buffers())
    initial = net.state_dict()
    old = None
    rows = []
    for step in range(3):
        state = read(f"state-{step}.pt")
        next_lr = settings["base"] * (step / settings["warmup"])
        expected = dict(
            **identity,
            step=step,
            parameters=list(params),
            buffers=list(buffers),
            trainable=[n for n, p in params.items() if p.requires_grad],
            scheduler=dict(
                clock.state_dict(),
                last_epoch=step,
                _step_count=step + 1,
                _last_lr=[next_lr],
            ),
        )
        metadata(state, expected, {"model", "optimizer", "torch_rng"})
        optimizer = state["optimizer"]
        need(
            set(optimizer) == {"param_groups", "state"}
            and fingerprint(optimizer["param_groups"])
            == fingerprint([dict(group, lr=next_lr)]),
            f"Invalid optimizer configuration at step {step}",
        )
        equal(state["torch_rng"], torch.get_rng_state(), "CPU RNG")
        values = state["model"]
        need(set(values) == set(initial), "Wrong model keys")
        for k, v in initial.items():
            if step == 0:
                equal(values[k], v, "initial " + k)
            else:
                fmt.finite(values[k], k)
                need(
                    values[k].shape == v.shape and values[k].dtype == v.dtype,
                    f"Wrong shape or dtype: {k}",
                )
        if old is None:
            need(optimizer["state"] == {}, "Unexpected initial momentum")
        else:
            lr = settings["base"] * ((step - 1) / settings["warmup"])
            trace = read(f"step-{step}.pt")
            metadata(
                trace,
                dict(
                    **identity,
                    step=step,
                    lr=lr,
                    inputs=fmt.tensor_info(x),
                    targets=fmt.tensor_info(y),
                ),
                {"logits", "loss", "losses", "gradients"},
            )
            check_loss(trace, y)
            changed = check_update(net, old, trace["gradients"], state, lr, group)
            need(
                (changed > 0) == (step == 2),
                "Wrong parameter change at step " + str(step),
            )
            for key in buffers:
                if key.endswith("num_batches_tracked"):
                    equal(values[key], initial[key] + step, key)
                elif not key.endswith(("running_mean", "running_var")):
                    equal(values[key], initial[key], key)
            rows.append(
                dict(
                    step=step,
                    lr=lr,
                    loss=trace["loss"],
                    momentum=len(optimizer["state"]),
                    changed_parameters=changed,
                    changed_buffers=sum(
                        not torch.equal(values[k], old["model"][k]) for k in buffers
                    ),
                )
            )
        old = state
    net.load_state_dict(state["model"], strict=True)
    return rows


def supervision(root, context, p0):
    proof = checked_json(root / "training.json", context["supervision"])
    rows = proof["members"]
    expected, train = mpgcn_supervision.registration(p0, rows)
    need(
        set(proof) == {"members", "sources", "targets"}
        and fingerprint(train) == fingerprint(context["train"])
        and fingerprint(mpgcn_fixed.document("train", rows)) == context["ticket_id"],
        "Wrong training source or ticket",
    )
    sources = {r["video"]: r for r in proof["sources"]}
    need(
        len(sources) == len(proof["sources"])
        and set(sources) == {v for v, _, _ in expected},
        "Unexpected training sources",
    )
    targets = []
    for (video, anchor, digest), label in zip(expected, proof["targets"], strict=True):
        record = sources[video]
        need(
            set(record) == {"video", "bytes", "sha256", "decoded"}
            and type(record["video"]) is int
            and record["sha256"] == digest
            and record["decoded"] == sum(v == video for v, _, _ in expected)
            and type(record["bytes"]) is int,
            f"Training video {video}: wrong registration",
        )
        field = label["field"]
        start, stop = label["start"], label["stop"]
        target = activity("train", video, anchor, f"{anchor}.jpg {field}")
        need(
            type(start) is int
            and type(stop) is int
            and 0 <= start < stop <= record["bytes"]
            and stop - start == len(field)
            and field.replace("-", "_") == fmt.CLASSES[target]
            and fingerprint(label)
            == fingerprint(
                dict(
                    video=video,
                    anchor=anchor,
                    start=start,
                    stop=stop,
                    field=field,
                    target=target,
                )
            ),
            f"Training member {video}-{anchor}: invalid binding",
        )
        targets.append(target)
    return torch.tensor(targets, dtype=torch.long)


def verify(source, *, receipt_sha256, p0, out=None):
    with fmt.seeded():
        doc = fmt.receipt(source, receipt_sha256)
        root = source.absolute().parent
        context = doc["context"]

        def read(name):
            return fmt.load(root, name, doc["files"])

        x = read(fmt.BATCH)
        need(
            x.shape == (16, *direct.mpgcn_direct.SHAPE)
            and fmt.tensor_info(x) == context["input"],
            "Changed training inputs",
        )
        targets = supervision(root, context, p0)
        net = direct.initialize()
        steps = audit(net, fmt.identity(context), x, targets, read)
        need(fingerprint(steps) == fingerprint(doc["steps"]), "Training report differs")
        return dict(
            run=context["run"],
            receipt_sha256=receipt_sha256,
            steps=steps,
            checkpoint_sha256=doc["checkpoint_sha256"],
            strict_reload=True,
            input_id=context["batch_id"],
            forward_calls=0,
            optimizer_steps=0,
            formal_eligible=False,
            version=version("utils/experiment/scoring/mpgcn_updates.py"),
        )
