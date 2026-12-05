"""Install the pinned MP-GCN Python sources locally before building or installing AT-SR."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory



FEEDER_SELECTION = b'''    feeder = data_args['feeder']
    preprocessing = kwargs.pop("pose_preprocessing", "official")
    if preprocessing == "atsr" and dataset == "volleyball":
        from .atsr_feeders.volleyball import ATSRVolleyballFeeder
        feeder = ATSRVolleyballFeeder
    elif preprocessing != "official":
        raise ValueError("Unsupported dataset or pose preprocessing: " + str(preprocessing))
'''


def adapted(name, raw):
    if name == "cli.py":
        module = raw.replace(b"from src.", b"from mpgcn.")
        return module.split(b"\n\nif __name__ == '__main__':")[0].rstrip() + b"\n"
    if name == "dataset/__init__.py":
        return raw.replace(b"    feeders = {", FEEDER_SELECTION + b"    feeders = {").replace(b"data_args['feeder'](phase=", b"feeder(phase=")
    return raw


def prepare(project, checkout=None):
    destination = project.resolve() / "models/mpgcn"
    meta = json.loads((destination / "upstream.json").read_bytes())
    with TemporaryDirectory() as temp:
        for name, entry in meta["files"].items():
            path = destination / name
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != entry["installed_sha256"]:
                    raise ValueError(f"Existing source differs: {path}")
                continue
            if checkout is None:
                checkout = Path(temp) / "MP-GCN"
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                subprocess.run(["git", "-C", str(checkout), "fetch", "--quiet", "--depth=1",
                                "https://github.com/" + meta["repository"] + ".git", meta["commit"]], check=True)
            raw = subprocess.check_output(["git", "-C", str(checkout), "show", meta["commit"] + ":" + entry["upstream"]])
            if hashlib.sha256(raw).hexdigest() != entry["source_sha256"]:
                raise ValueError(f"Upstream source differs: {entry['upstream']}")
            data = adapted(name, raw)
            if hashlib.sha256(data).hexdigest() != entry["installed_sha256"]:
                raise ValueError(f"Adaptation differs from frozen implementation: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent) as staged:
                staged.write(data)
                staged.flush()
                os.link(staged.name, path)
    return len(meta["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="existing Git checkout containing the upstream commit")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(f"Verified {prepare(args.project, args.checkout)} MP-GCN files")
