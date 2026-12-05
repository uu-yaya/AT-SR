from atsr.recognizers.profiles import artifact
from atsr.recognizers.registry import RECOGNIZERS
from utils.readers.clip import indices


class Recognizer:
    def __init__(self, exp, spec):
        self.spec = spec
        self.source = artifact(exp.root, spec, "weight")
        self.adapter = RECOGNIZERS[spec["adapter"]](exp.root, spec)
        self.device = self.adapter.device
        self.class_indices = indices(spec["classes"], exp.dataset["classes"])

    def select(self, clip):
        times = clip.select(self.spec)
        self.adapter.check_frames(clip.frames, clip.frames[times])
        return times, indices(clip.persons, self.adapter.person_ids)

    def predict(self, clip, xy, remaining, times, people):
        crop = xy[times][:, people]
        ball = clip.ball[times]
        mask = remaining[times][:, people] if remaining is not None else None
        inputs_needed = self.spec["requires"]
        if "boxes" in inputs_needed and clip.boxes is None:
            raise ValueError("The shared input lacks aligned COMPOSER person boxes")
        scores, inputs = self.adapter.predict(
            crop,
            ball,
            remaining=mask,
            joint_types=clip.joint_types[times][:, people] if "joint_types" in inputs_needed else None,
            boxes=clip.boxes[times][:, people] if "boxes" in inputs_needed else None,
        )
        return scores[self.class_indices], dict(zip(self.spec["features"], inputs, strict=True))
