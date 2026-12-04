"""Install the built wheel into a fresh environment and run inference outside the checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(wheel, weights, output, reference_repair=None):
    project = Path(__file__).resolve().parents[1]
    examples = project/"examples/volleyball"
    clean_env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "ATSR_WEIGHTS", "ATSR_EVAL_RUN", "ATSR_SCORE_LABELS"):
        clean_env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="atsr-wheel-") as directory:
        root = Path(directory).resolve()
        bin_dir = root/"env/bin"
        def call(command):
            return subprocess.run(list(map(str, command)), cwd=root, env=clean_env, check=True, capture_output=True, text=True).stdout
        call(["uv","venv",root/"env","--python",sys.executable])
        constraints = root/"constraints.txt"
        call(["uv","export","--project",project,"--frozen","--no-emit-project","--no-hashes","--no-header","--output-file",constraints])
        call(["uv","pip","install","--python",bin_dir/"python","--constraint",constraints,wheel])
        probe = call([bin_dir/"python","-I","-c",
            "import atsr,mpgcn,evaluation,experiments.f1,json;from pathlib import Path; "
            "from experiments.f1.config import protocol; from atsr.pad import get_parameters; "
            "print(json.dumps(dict(modules=[m.__file__ for m in (atsr,mpgcn,evaluation,experiments.f1)], "
            "versions=len(protocol()[1]), threshold=get_parameters().threshold, release=atsr.__version__)))"])
        info = json.loads(probe)
        if not all(Path(name).resolve().is_relative_to(root/"env") for name in info["modules"]):
            raise ValueError(f"独立环境 {root / 'env'} 实际导入 {info['modules']}")
        call([bin_dir/"atsr-repair",examples/"human.npy",root/"repaired.npz"])
        match = {}
        if reference_repair:
            import numpy as np
            with np.load(reference_repair, allow_pickle=False) as before, np.load(root/"repaired.npz", allow_pickle=False) as after:
                if set(before.files) != set(after.files):
                    raise ValueError("Unexpected repair output fields")
                for field in before.files:
                    if before[field].dtype != after[field].dtype or not np.array_equal(before[field], after[field]):
                        raise ValueError(f"Different repair output: {field}")
                    match[field] = hashlib.sha256(before[field].tobytes()).hexdigest()
        call([bin_dir/"atsr-evaluate","--help"])
        call([bin_dir/"mpgcn","--help"])
        prediction = json.loads(call([bin_dir/"atsr-predict",examples/"human.npy",examples/"ball.npy","--weights",weights]))
        historic = json.loads((examples/"provenance.json").read_bytes())["single_window"]["expected_logits"]
        error = max(abs(x-y) for x,y in zip(prediction["logits"], historic, strict=True))
        if error > .0002 or prediction["class_id"] != historic.index(max(historic)):
            raise ValueError("安装后的识别结果与 C2 冻结结果有差异")
        result = dict(success=True, wheel=wheel.name, wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
            python=sys.version.split()[0], wheel_isolated=True, installed_modules=["atsr","mpgcn","evaluation","experiments.f1"],
            commands=["atsr-repair","atsr-evaluate","atsr-predict","mpgcn"], release=info["release"], versions=info["versions"],
            repair_fields_equal=match, threshold=info["threshold"], prediction=prediction, max_abs_logit=error)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        print(f"{wheel.name}: isolated inference passed, max logit difference {error:g}")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference-repair",type=Path)
    a=p.parse_args()
    run(a.wheel.resolve(),a.weights.resolve(),a.output.resolve(), a.reference_repair)
