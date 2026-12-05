"""Generate the author's derived Volleyball arrays into a new, explicit destination."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from mpgcn.reader.volleyball_reader import VolleyBall_Reader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    p.add_argument("--phase", required=True, choices=["train", "eval"])
    args = p.parse_args()
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    if args.destination.exists():
        raise FileExistsError(args.destination)
    with TemporaryDirectory(dir=args.destination.parent) as directory:
        generated = Path(directory) / "arrays"
        VolleyBall_Reader(args.source, generated).gendata(args.phase)
        generated.rename(args.destination)


if __name__ == "__main__":
    main()
