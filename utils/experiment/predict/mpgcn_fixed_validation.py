"""V07 的盲预测。入口只接收模型、固定批的有序键和张量。"""

import torch

from utils.io import need
from .. import mpgcn_updates as fmt
from .mpgcn_validation import records


def blind(net, keys, x):
    captured = []

    def capture(module, args):
        need(
            torch.is_inference_mode_enabled()
            and not torch.is_grad_enabled()
            and all(not m.training for m in module.modules()),
            "Expected eval under inference mode",
        )
        captured.append(fmt.tensor_info(args[0]))

    hook = net.register_forward_pre_hook(capture)
    try:
        scores, _ = net(x)
    finally:
        hook.remove()
    need(len(captured) == 1, "Missing or repeated validation forward")
    return dict(input=captured[0], rows=records(keys, scores), eval=True, grad=False)
