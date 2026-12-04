"""Adapt Volleyball MP-GCN's native person order, temporal window and four streams."""
import numpy as np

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
        return forward(self.network,self.device,streams[None])[0],tuple(streams)
