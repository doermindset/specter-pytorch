import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CLEAR_MEMO_EVERY = 2000


def make_scicse_record(record):
    paper_id = record.get("source_paper_id")
    source_title_abstract = record.get("source_title_abstract")

    if paper_id is None:
        return None

    if source_title_abstract is None:
        return None

    if "input_ids" not in source_title_abstract:
        return None

    if "attention_mask" not in source_title_abstract:
        return None

    new_record = {
        "source_title_abstract": {
            "input_ids": source_title_abstract["input_ids"],
            "attention_mask": source_title_abstract["attention_mask"],
        },
        "source_paper_id": str(paper_id),
    }

    return str(paper_id), new_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/val_converted.pkl")
    parser.add_argument("--output", default="data/val_scicse.pkl")
    args = parser.parse_args()

    seen_ids = set()
    read = 0
    written = 0
    skipped_duplicates = 0
    skipped_invalid = 0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.input} -> writing {args.output}")
    print("field: source")

    with open(args.input, "rb") as f_in, open(args.output, "wb") as f_out:
        unpickler = pickle.Unpickler(f_in)
        pickler = pickle.Pickler(f_out, protocol=pickle.HIGHEST_PROTOCOL)

        while True:
            try:
                record = unpickler.load()
            except EOFError:
                break
            read += 1
            result = make_scicse_record(record)
            if result is None:
                skipped_invalid += 1
                continue
            paper_id, new_record = result
            if paper_id in seen_ids:
                skipped_duplicates += 1
                continue
            seen_ids.add(paper_id)
            pickler.dump(new_record)
            written += 1
            if written % CLEAR_MEMO_EVERY == 0:
                pickler.clear_memo()
                print(
                    f"{written} written "
                    f"({read} triplets read, "
                    f"{skipped_duplicates} duplicates skipped, "
                    f"{skipped_invalid} invalid skipped)"
                )
        pickler.clear_memo()

    print(f"DONE read={read} written={written}")
    print(f"duplicates skipped={skipped_duplicates}")
    print(f"invalid skipped={skipped_invalid}")


if __name__ == "__main__":
    main()
