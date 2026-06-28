import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sample_pkl(src: Path, dst: Path, n: int) -> int:
    """Copy the first `n` pickled records from `src` to `dst`, record-by-record."""
    written = 0
    with open(src, "rb") as f_in, open(dst, "wb") as f_out:
        unpickler = pickle.Unpickler(f_in)
        pickler = pickle.Pickler(f_out)
        while written < n:
            try:
                rec = unpickler.load()
            except EOFError:
                break
            pickler.dump(rec)
            written += 1
    return written


def sample_json(src: Path, dst: Path, n: int) -> int:
    """Take the first `n` items of a {id: paper} JSON dict into a new dict."""
    with open(src, "r") as f:
        data = json.load(f)
    subset = dict(itertools.islice(data.items(), n))
    with open(dst, "w") as f:
        json.dump(subset, f)
    return len(subset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="examples per file (default 100)")
    ap.add_argument("--train", type=Path, default=Path("data/train_converted.pkl"))
    ap.add_argument("--val", type=Path, default=Path("data/val_converted.pkl"))
    ap.add_argument("--test", type=Path, default=Path("data/scidocs/paper_metadata_mag_mesh.json"))
    args = ap.parse_args()

    jobs = [
        ("train", args.train, sample_pkl),
        ("val", args.val, sample_pkl),
        ("test", args.test, sample_json),
    ]

    results = {}
    for name, src, fn in jobs:
        if not src.exists():
            print(f"Skipped {name}: {src} not found")
            continue
        dst = src.with_name(f"{src.stem}_sample{src.suffix}")
        count = fn(src, dst, args.n)
        results[name] = (dst, count)
        print(f"{name}: {count} examples -> {dst}")


if __name__ == "__main__":
    main()
