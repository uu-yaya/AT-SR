"""V05。显式启动，训练用途限定在同一固定批的两次更新。"""

import numpy as np
import torch
from torch.nn import functional as F

from utils.io import need, save, sha

from .. import mpgcn_updates as fmt
from ..inputs import mpgcn_fixed, mpgcn_supervision
from ..inputs.build import fingerprint
from ..mpgcn_verify import ROOT
from . import mpgcn_batch
from . import mpgcn_direct as direct
from .handoff import only
from .mpgcn_schedule import optimizer_for, plan


def snapshot(net, opt, clock, identity, step, root):
    state = net.state_dict()
    for name, value in state.items():
        fmt.finite(value, name)
    for entry in opt.state.values():
        fmt.finite(entry["momentum_buffer"], "momentum")
    fmt.save_state(
        root,
        f"state-{step}.pt",
        dict(
            **identity,
            step=step,
            model=state,
            parameters=list(dict(net.named_parameters())),
            trainable=[k for k, p in net.named_parameters() if p.requires_grad],
            buffers=list(dict(net.named_buffers())),
            optimizer=opt.state_dict(),
            scheduler=clock.state_dict(),
            torch_rng=torch.get_rng_state(),
        ),
    )


def forward_backward(net, x, y):
    captured = []
    hook = net.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    try:
        logits, _ = net(x)
    finally:
        hook.remove()
    need(len(captured) == 1 and torch.equal(captured[0], x), "Model input changed")
    need(logits.shape == (16, 8) and logits.dtype == torch.float32, "Unexpected logits")
    fmt.finite(logits, "logits")
    losses = F.cross_entropy(logits, y, reduction="none")
    loss = F.cross_entropy(logits, y)
    fmt.finite(losses, "losses")
    fmt.finite(loss, "loss")
    loss.backward()
    gradients = {}
    for name, param in net.named_parameters():
        if param.requires_grad:
            fmt.finite(param.grad, name)
            gradients[name] = param.grad.detach().clone()
        else:
            need(param.grad is None, f"Unexpected gradient for {name}")
    return dict(
        logits=logits.detach(),
        losses=losses.detach(),
        loss=loss.item(),
        gradients=gradients,
    )


def two_steps(net, x, y, identity, root):
    fmt.check_batch(x, y)
    need(
        identity["mode"] == "Verify" and not torch.is_inference_mode_enabled(),
        "Verify updates only",
    )
    net.train()
    opt, clock = optimizer_for(net.parameters())
    schedule = plan()
    need(
        not opt.state and clock.last_epoch == 0,
        "Expected fresh optimizer and scheduler",
    )
    snapshot(net, opt, clock, identity, 0, root)
    rows = []
    inputs = fmt.tensor_info(x)
    targets = fmt.tensor_info(y)
    for i in range(2):
        lr = opt.param_groups[0]["lr"]
        need(
            clock.last_epoch == i
            and clock.get_last_lr() == [lr]
            and lr == schedule["base"] * (i / schedule["warmup"]),
            f"Unexpected learning rate at step {i}",
        )
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        buffers = {k: b.clone() for k, b in net.named_buffers()}
        opt.zero_grad(set_to_none=True)
        with direct.direct_only(), only(ROOT / "uv.lock"), torch.enable_grad():
            trace = forward_backward(net, x, y)
        need(
            inputs == fmt.tensor_info(x) and targets == fmt.tensor_info(y),
            "Batch changed",
        )
        fmt.save_state(
            root,
            f"step-{i + 1}.pt",
            dict(
                **identity, step=i + 1, lr=lr, inputs=inputs, targets=targets, **trace
            ),
        )
        opt.step()
        clock.step()
        changed = 0
        for name, p in net.named_parameters():
            if p.requires_grad:
                need("momentum_buffer" in opt.state[p], f"Missing momentum for {name}")
                changed += int(not torch.equal(p, before[name]))
            else:
                need(
                    p not in opt.state and torch.equal(p, before[name]),
                    f"Changed frozen parameter {name}",
                )
        need((changed > 0) == (i == 1), f"Unexpected parameter changes at step {i + 1}")
        snapshot(net, opt, clock, identity, i + 1, root)
        rows.append(
            dict(
                step=i + 1,
                lr=lr,
                loss=trace["loss"],
                momentum=len(opt.state),
                changed_parameters=changed,
                changed_buffers=sum(
                    not torch.equal(b, buffers[k]) for k, b in net.named_buffers()
                ),
            )
        )
    return rows


def claim(root):
    # 同一受控输出区只准启动一次。中断也必须先检查残件。
    with (root.parent / "mpgcn-v05.claim").open("x") as handle:
        handle.write(root.name + "\n")


def verify(source, *, p0, annotations, out):
    need(
        source.name == "train.json" and not out.resolve().is_relative_to(ROOT),
        "Fixed training ticket and external controlled output required",
    )
    out.chmod(0o700)
    need(
        not (out.parent / "mpgcn-v05.claim").exists(),
        "V05 already started here; use read-only review",
    )
    rows, actual, expected, _ = mpgcn_batch.inputs(source, "train")
    members, registration = mpgcn_supervision.registration(p0, rows)
    need(
        actual.shape == (16, *direct.mpgcn_direct.SHAPE)
        and actual.dtype == np.float32
        and np.isfinite(actual).all()
        and np.array_equal(actual, expected),
        "Invalid clean training input",
    )
    x = torch.from_numpy(actual)
    with fmt.seeded():
        settings = fmt.settings()
        net = direct.initialize()
        claim(out)
        training = mpgcn_supervision.collect(annotations, members)
        y = torch.tensor(
            [item["target"] for item in training["targets"]], dtype=torch.long
        )
        fmt.check_batch(x, y)
        training["members"] = rows
        save(out / "training.json", training)
        fmt.save_state(out, fmt.BATCH, x)
        context = dict(
            run=out.name,
            settings=settings,
            train=registration,
            batch_id=fingerprint(rows),
            ticket_id=fingerprint(mpgcn_fixed.document("train", rows)),
            input=fmt.tensor_info(x),
            supervision=sha(out / "training.json"),
            batch_sha256=sha(out / fmt.BATCH),
        )
        steps = two_steps(net, x, y, fmt.identity(context), out)
    hashes = {
        name: sha(out / name) for name in (*fmt.FILES, fmt.BATCH, "training.json")
    }
    need(
        hashes[fmt.BATCH] == context["batch_sha256"]
        and hashes["training.json"] == context["supervision"],
        "Changed supervision or input",
    )
    return dict(
        context=context,
        files=hashes,
        steps=steps,
        checkpoint_sha256=hashes["state-2.pt"],
        access=dict(
            members=len(rows),
            human_ball=2 * len(rows),
            annotation_files=len(training["sources"]),
            annotation_bytes=sum(f["bytes"] for f in training["sources"]),
            activities=len(training["targets"]),
        ),
    )
