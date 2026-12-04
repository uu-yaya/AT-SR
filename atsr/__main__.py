"""File-oriented entry point for one observed skeleton window."""
import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
from . import __version__, recognition_features, repair_window


def main():
    parser = argparse.ArgumentParser(description="AT-SR frozen single-window pose repair")
    parser.add_argument("--version", action="version", version="AT-SR " + __version__)
    parser.add_argument("coordinates", type=Path, help="input .npy in (20, players, 17, 2) order")
    parser.add_argument("output", type=Path, help="new .npz file")
    for key in ("observed", "occupied", "ball"):
        parser.add_argument("--" + key, type=Path, help=key + " array (.npy)")
    args = parser.parse_args()
    def load(path):
        return None if path is None else np.load(path, allow_pickle=False)
    result = repair_window(load(args.coordinates), observed=load(args.observed), occupied=load(args.occupied))
    out = {k: getattr(result, k) for k in ("coordinates", "post_valid", "M_remain", "offset_accepted",
                                           "offset_changed", "missing_recovered")}
    out.update(pad_state=result.pad.state, pad_reject=result.pad.reject, version=__version__)
    if args.ball:
        out["features"] = recognition_features(result, load(args.ball))
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as file:
        np.savez_compressed(file, **out)
        file.flush()
        os.link(file.name, args.output)


if __name__ == "__main__":
    main()
