"""输入准备中的独立核验。共享产物按内容寻址，每次调用另存实验回执。"""

from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import yaml

from utils.io import now, save, sha
from utils.readers.registry import reader_type, reader_identity, audit_factory
from .build import fingerprint


def prepare_research(config: Path, stage: str):
    config = config.resolve()
    directory = config.parent
    spec = yaml.safe_load(config.read_bytes())
    options = spec["p0"]
    allowed = {"mode", "splits", "artifacts", "fixture"}
    unknown = (set(options) - allowed) | (set(spec) - {"schema", "project_root", "dataset", "p0", "name"})
    if unknown:
        raise ValueError(f"Unsupported {stage} overrides: {sorted(unknown)}")
    mode = options["mode"]
    if spec["schema"] != "atsr.experiment.v2" or mode not in ("Debug", "Verify"):
        raise ValueError("P0 checks require Debug or Verify, never Formal")
    root = (directory / spec["project_root"]).resolve()
    dataset = directory / spec["dataset"]
    cfg = yaml.safe_load(dataset.read_bytes())
    adapter = reader_type(cfg["adapter"])
    factory = audit_factory(cfg["adapter"])
    factory.validate_config(cfg)
    source = factory(cfg, root, directory, options)
    result = source.scan()
    result.update(
        implementation=sha(Path(__file__)),
        mode=mode,
        formal=False,
        reader=reader_identity(cfg["adapter"], adapter),
        dataset_sha256=sha(dataset),
        numpy=np.__version__,
    )
    shared = (root / options.get("artifacts", "artifacts")).resolve() / mode / stage
    shared.mkdir(parents=True, exist_ok=True)
    path = shared / (fingerprint(result) + ".json")
    if path.exists():
        from utils.io import read

        if fingerprint(read(path)) != path.stem:
            raise ValueError(f"Damaged audit reference: {path}")
    else:
        save(path, result)
    work = directory / "workdir" / "inputs" / stage
    work.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        run_id=uuid4().hex,
        artifact=str(path),
        sha256=sha(path),
        experiment=spec,
        dataset=cfg,
        config_sha256=sha(config),
        dataset_path=str(dataset.resolve()),
        time=now(),
        command=sys.argv,
        source=str(source.root),
        ok=result["ok"],
    )
    ref = work / (fingerprint(receipt) + ".json")
    save(ref, receipt)
    print(ref)
    if not result["ok"]:
        raise SystemExit(2)
