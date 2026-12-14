"""适配 Volleyball 版 MP-GCN 的原生人物顺序、时间窗口和四路特征。"""
import numpy as np

from atsr.terminal import current
from atsr.recognition import forward, load_model
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from .profiles import artifact


class MPGcnVolleyball:
    def __init__(self, root, spec):
        device = None if spec["device"]=="auto" else spec["device"]
        self.network,self.device = load_model(artifact(root,spec,"weight"),device,profile=spec)
        self.person_ids = self.network.atsr_person_ids

    def check_frames(self, original, selected):
        if (len(selected) != self.network.atsr_input_shape[2] or not np.array_equal(original,selected)
                or not np.all(np.diff(selected)==1)):
            raise ValueError("MP-GCN frame IDs differ from its frozen full-supervision window")

    def predict(self, xy, ball, *, remaining, **context):
        streams = build_features(xy,ball,remaining).astype(np.float32)
        if trace := current.get():
            trace.features("MSFE", ("J", "V", "B", "M"), streams, ball, remaining)
        return forward(self.network,self.device,streams[None])[0],tuple(streams)
