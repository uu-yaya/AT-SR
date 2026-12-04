"""Run the authors' Volleyball network on frame- and track-aligned AT-SR coordinates."""
from dataclasses import dataclass
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import yaml

from .profiles import artifact, resource, verify


def author_modules(source, files):
    """Load pinned upstream code in a private namespace; keep the original checkout read-only."""
    source = Path(source).resolve()
    for rel, checksum in files.items():
        verify(source / rel, checksum)
    namespace = "_atsr_composer_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    if namespace+".composer" in sys.modules:
        return sys.modules[namespace+".volleyball"], sys.modules[namespace+".composer"]
    package = ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    for rel in ("datasets/volleyball.py", "models/misc.py", "models/position_encoding.py",
                "models/transformer.py", "models/tnt_four_scales_with_ball.py", "models/composer.py"):
        path = source / rel
        name = namespace + "." + path.stem
        module = ModuleType(name)
        module.__file__ = str(path)
        module.__package__ = namespace
        code = path.read_text().replace("from models.", "from .")
        if path.stem == "composer":
            # The four upstream transfers hard-code CUDA even on CPU. The graph path is cwd-relative.
            if code.count(".cuda()") != 4 or code.count("'models/joint_graph.txt'") != 1:
                raise ValueError("Unrecognized COMPOSER device/graph code")
            code = code.replace(".cuda()", ".to(device)").replace("'models/joint_graph.txt'",repr(str(source/"models/joint_graph.txt")))
            # Only Collective uses this dependency; import in that branch.
            code = code.replace("from kmeans_pytorch import kmeans\n","")
            call = next(line for line in code.splitlines() if "= kmeans(" in line)
            indent = call[:len(call)-len(call.lstrip())]
            code = code.replace(call, indent+"from kmeans_pytorch import kmeans\n"+call)
        exec(compile(code, str(path), "exec"), module.__dict__)
        sys.modules[name] = module
    return sys.modules[namespace+".volleyball"], sys.modules[namespace+".composer"]


@dataclass
class Composer:
    spec: dict
    args: SimpleNamespace
    training_stats: dict
    dataset_module: object
    model: torch.nn.Module
    device: str

    @classmethod
    def load(cls, root, spec):
        source = artifact(root,spec,"source")
        mod, network_module = author_modules(source, spec["source_hashes"])
        config_path = source / spec["model_config"]
        verify(config_path, spec["model_config_sha256"])
        args = SimpleNamespace(**yaml.safe_load(config_path.read_bytes()))
        stats_path = resource(spec["stats"])
        verify(stats_path, spec["stats_sha256"])
        record = json.loads(stats_path.read_bytes())
        if (args.dataset_name != "volleyball" or args.olympic_split or not args.ball_trajectory_use
                or args.T != len(range(*spec["frame_offsets"],spec["stride"]))
                or args.frame_sampling != spec["stride"] or spec["features"] != ["joint_track","ball_track"]):
            raise ValueError("COMPOSER profile differs from the original-split author configuration")
        # Native class aliases are assigned before the author's label-file reader is called.
        declared = next(node.value for node in ast.walk(ast.parse((source/"datasets/volleyball.py").read_text()))
                        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Attribute) and
                        t.attr=="idx2class" for t in node.targets))
        order = ast.literal_eval(declared)
        if any(name not in order[i] for i,name in enumerate(spec["classes"])):
            raise ValueError("Class order differs from the native COMPOSER output")
        weight = artifact(root,spec,"weight")
        verify(weight, spec["weight_sha256"])
        checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
        if checkpoint["epoch"] != spec["epoch"] or len(spec["classes"]) != args.num_classes:
            raise ValueError("COMPOSER checkpoint epoch or class count differs")
        for key in ("N","J","T","num_classes","TNT_hidden_dim","TNT_n_layers","ball_trajectory_use",
                    "group_person_frame_idx","frame_start_idx","frame_end_idx","frame_sampling","olympic_split"):
            if getattr(args,key) != getattr(checkpoint["cfg"],key):
                raise ValueError(f"COMPOSER checkpoint configuration differs: {key}")
        net = network_module.COMPOSER(args)
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        device = spec["device"]
        return cls(spec,args,record["stats"],mod,net.to(device).eval(),device)

    def features(self, xy, joint_types, ball, boxes):
        args, stats = self.args, self.training_stats
        if (xy.shape != (args.T,args.N,args.J,2) or joint_types.shape != xy.shape[:-1] or
                ball.shape != (args.T,2) or boxes.shape != (args.T,args.N,4)):
            raise ValueError("COMPOSER features require aligned joints, tracks and ball")
        def normalized(values, channels):
            means = np.array([stats[key+"_mean"] for key in channels])
            stds = np.array([stats[key+"_std"] for key in channels])
            return (values-means)/stds
        def position_and_motion(values, prefix):
            delta = np.diff(values, axis=0, prepend=values[:1])
            return normalized(np.concatenate((values,delta),axis=-1),
                              [prefix+a+"coords" for a in ("x","y","dx","dy")])
        bounds = (args.image_w-1,args.image_h-1)
        xy = np.clip(np.asarray(xy,dtype=np.float64),0,bounds)
        ball = np.clip(ball,0,bounds)
        joints = np.concatenate((xy,joint_types[...,None]),axis=-1)
        metric = np.ones(xy.shape[:-1])
        for t in range(1,args.T):
            for n in range(args.N):
                for j in range(args.J):
                    metric[t,n,j] = self.dataset_module.oks_one_keypoint_compute(
                        joints[t,n,j],joints[t-1,n,j],boxes[t,n],boxes[t-1,n])
        person_mean = np.broadcast_to(metric.mean(axis=-1,keepdims=True), metric.shape)
        native = self.dataset_module.Volleyball.__new__(self.dataset_module.Volleyball)
        relative = np.stack([native.personwise_normalization(torch.tensor(frame,dtype=torch.float32)).numpy()
                             for frame in xy])
        joint_values = np.concatenate((position_and_motion(xy,"joint_"),metric[...,None],person_mean[...,None],
                                       relative,joint_types[...,None],xy),axis=-1)
        ball_values = np.concatenate((position_and_motion(ball,"ball_"),ball),axis=-1)
        return (np.ascontiguousarray(joint_values.transpose(1,2,0,3),dtype=np.float32),
                np.ascontiguousarray(ball_values,dtype=np.float32))

    def forward(self, inputs):
        joint, ball = (torch.from_numpy(v).unsqueeze(0).to(self.device) for v in inputs)
        with torch.inference_mode():
            logits = self.model(joint,ball)[0][-1][-1][0].detach().cpu().numpy().copy()
        if logits.shape != (self.args.num_classes,) or not np.isfinite(logits).all():
            raise ValueError("Invalid author group logits")
        return logits

    @property
    def person_ids(self):
        return range(self.args.N)

    def check_frames(self, original, selected):
        args = self.args
        native = original[args.frame_start_idx:args.frame_end_idx+1:args.frame_sampling]
        if not np.array_equal(native,selected):
            raise ValueError("Original frame IDs differ from the author's sampler")

    def predict(self, xy, ball, *, remaining, joint_types, boxes):
        if remaining is not None:
            raise ValueError("RMFM is an MP-GCN control")
        inputs = self.features(xy,joint_types,ball,boxes)
        return self.forward(inputs),inputs
