"""Score a complete prediction freeze. Outputs may be written outside a read-only run."""
from pathlib import Path

from evaluation.io import save, sha


def run():
    from . import bootstrap, coordinate_score, recognition_score
    from .context import PRED, SCORE, SCORE_RECEIPTS
    SCORE.mkdir(parents=True, exist_ok=True)
    SCORE_RECEIPTS.mkdir(parents=True, exist_ok=True)
    recognition_score.run()
    coordinate_score.run()
    bootstrap.run()
    save(SCORE_RECEIPTS / "scores_frozen.json", {
        "prediction_sha256": sha(PRED / "predictions_frozen.json"),
        "files": {p.name: sha(p) for p in sorted(SCORE.iterdir()) if p.is_file()}})
