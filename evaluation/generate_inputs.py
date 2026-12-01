"""Generate each paired draw once, recording observations and scoring truth separately."""
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

from .io import mapped, need, new_array, now, protocol, read, save, sha, verify_files
from .perturbations import draw_shared, reconstruct


def generate(run, human_file, ball_file, roster_file, profile):
    config, matrix, frozen = protocol()
    names = read(roster_file) if str(roster_file).endswith(".json") else mapped(roster_file).tolist()
    names = list(names)
    videos = [int(name.split("-")[0]) for name in names]
    need(names and len(set(names)) == len(names) and all(len(n.split("-")) == 2 and
         all(x.isdigit() for x in n.split("-")) for n in names), "需要有序且唯一的视频号-样本号")
    if profile == "official":
        need(len(names) == config["official_eval"]["planned_evaluation_samples"] and
             list(dict.fromkeys(videos)) == config["official_eval"]["evaluation_video_ids"], "官方测试身份或顺序不一致")
    else:
        need(profile == "development" and set(videos) <= set(config["historical_r2"]["development"]["videos"]),
             "开发复现只能使用已登记的开发视频")
    human, balls = mapped(human_file), mapped(ball_file)
    identity = {}
    if profile == "official":
        identity = json.loads(files("evaluation").joinpath("protocols","volleyball","group","official_input_identity.json").read_bytes())
        if human.ndim == 5 and human.shape[1] == 41:
            need(sha(human_file) == identity["verified_container_sha256"]["eval_data.npy"], "官方完整人体容器身份不同")
        if balls.ndim == 4 and balls.shape[1] == 41:
            need(sha(ball_file) == identity["verified_container_sha256"]["eval_object_data.npy"], "官方完整球容器身份不同")
    if human.shape == (len(names), 41, 12, 17, 3):
        human = human[:, 10:30, :, :, :2]
    if balls.shape == (len(names), 41, 1, 3):
        balls = balls[:, 10:30, 0, :2]
    need(human.shape == (len(names), 20, 12, 17, 2) and balls.shape == (len(names), 20, 2),
         "人体、球和样本清单维度不一致")
    need(np.issubdtype(human.dtype, np.number) and np.issubdtype(balls.dtype, np.number), "坐标数据类型无效")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    need(not any(run.iterdir()), "输入生成需要空的运行目录，以保护已有实验")
    for sub in ("inputs", "evaluation_only", "coordinates", "predictions", "scores", "receipts"):
        (run / sub).mkdir()
    inp, truth, rec = (run / sub for sub in ("inputs", "evaluation_only", "receipts"))
    clean = new_array(inp / "P0.npy", human.shape, np.float64)
    clean[:] = human
    clean.flush()
    np.save(inp / "ball.npy", np.ascontiguousarray(balls))
    save(inp / "roster.json", names)
    if identity:
        verify_files(inp, {k:identity["sealed_file_sha256"][k] for k in ("P0.npy","ball.npy","roster.json")})
    import shutil
    shutil.copyfile(inp / "P0.npy", truth / "reference.npy")
    conditions = {}
    for row in matrix.values():
        missing = row["missing"]
        conditions[row["condition"]] = dict(missing="原始" if missing == "none" else missing,
            missing_pct=10 if missing == "S10" else 20 if missing == "P20" else 0, length=5,
            magnitude=int(row["offset_L"]), ratio=int(row["offset_pct"]), mode="加权")
    opts = dict(frozen, master_seed=frozen["master_seed"] if profile == "official" else frozen["development_master"])
    weights = np.asarray(frozen["joint_weights"], np.float64)
    parts = tuple(np.asarray(a, np.int64) for a in frozen["joint_parts"])
    failures = {}
    for draw in (1, 2, 3):
        targets = {k: new_array(inp / (k + ".npy"), clean.shape, np.float64)
                   for k, row in matrix.items() if int(row["draw"]) == draw}
        masks = {k: np.zeros(clean.shape[:-1], bool) for k in ("S10", "P20")}
        unit = np.zeros(clean.shape, np.float64)
        failures[str(draw)] = []
        for i, name in enumerate(names):
            try:
                need(np.isfinite(clean[i]).all(), "原始人体坐标含非有限值")
                gaps, delta = draw_shared(clean[i], name, draw, profile, conditions, opts, weights, parts, ["weighted"])
            except ValueError as exc:
                failures[str(draw)].append(dict(row=i, sample=name, reason=str(exc)))
                for a in targets.values():
                    a[i].fill(np.nan)
                continue
            for mode in masks:
                masks[mode][i] = gaps[mode]
            unit[i] = delta["weighted"]
            for version, array in targets.items():
                array[i] = reconstruct(clean[i], conditions[matrix[version]["condition"]], gaps, delta)
        for a in targets.values():
            a.flush()
        np.savez_compressed(truth / f"s{draw}.npz", **masks, weighted=unit)
    if identity:
        verify_files(inp, identity["sealed_file_sha256"])
        verify_files(truth, identity["scoring_file_sha256"])
    save(rec / "inputs_frozen.json", dict(files={p.name: sha(p) for p in sorted(inp.iterdir())},
         truth={p.name: sha(p) for p in sorted(truth.iterdir())}, failures=failures, at=now(), n=len(names),
         versions=list(matrix), seed=opts["master_seed"], profile=profile, input_roster_sha256=sha(roster_file),
         source_human_sha256=sha(human_file), source_ball_sha256=sha(ball_file)))
