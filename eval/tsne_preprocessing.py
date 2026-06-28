import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from tqdm import tqdm


DEFAULT_EMBEDDINGS_PATH = "data/embeddings/scibert.jsonl"
DEFAULT_MAG_CSV_PATHS = [
    "data/scidocs/mag/train.csv",
    "data/scidocs/mag/val.csv",
    "data/scidocs/mag/test.csv",
]
DEFAULT_OUTPUT_PATH = "data/embeddings/labeled/scibert_mag_filtered.jsonl"


CLASS_LABEL_TO_NAME = {
    0: "Art",
    1: "Biology",
    2: "Business",
    3: "Chemistry",
    4: "Computer science",
    5: "Economics",
    6: "Engineering",
    7: "Environmental science",
    8: "Geography",
    9: "Geology",
    10: "History",
    11: "Materials science",
    12: "Mathematics",
    13: "Medicine",
    14: "Philosophy",
    15: "Physics",
    16: "Political science",
    17: "Psychology",
    18: "Sociology",
}


USED_CLASS_LABELS = {
    2,   # Business
    3,   # Chemistry
    4,   # Computer science
    5,   # Economics
    6,   # Engineering
    7,   # Environmental science
    12,  # Mathematics
    13,  # Medicine
    15,  # Physics
    18,  # Sociology
}


def load_mag_rows(csv_paths, allowed_class_labels=None):
    paper_to_class = {}
    row_counts = {}
    kept_counts = {}
    skipped_counts = {}

    if allowed_class_labels is not None:
        allowed_class_labels = set(allowed_class_labels)

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)

        if "pid" not in df.columns:
            raise ValueError(f"{csv_path} must contain a 'pid' column")

        if "class_label" not in df.columns:
            raise ValueError(f"{csv_path} must contain a 'class_label' column")

        row_counts[csv_path] = len(df)
        kept_counts[csv_path] = 0
        skipped_counts[csv_path] = 0

        for _, row in df.iterrows():
            paper_id = row["pid"]
            class_label = int(row["class_label"])

            if allowed_class_labels is not None and class_label not in allowed_class_labels:
                skipped_counts[csv_path] += 1
                continue

            if paper_id in paper_to_class and paper_to_class[paper_id] != class_label:
                raise ValueError(
                    f"Conflicting class labels for paper {paper_id}: "
                    f"{paper_to_class[paper_id]} vs {class_label}"
                )

            paper_to_class[paper_id] = class_label
            kept_counts[csv_path] += 1

    print("MAG rows loaded:")
    for path, count in row_counts.items():
        print(f"  {path}: {count} rows")
        print(f"    kept: {kept_counts[path]}")
        print(f"    skipped by class filter: {skipped_counts[path]}")

    print(f"Unique paper ids from filtered MAG rows: {len(paper_to_class)}")

    if allowed_class_labels is not None:
        print("Allowed classes:")
        for label in sorted(allowed_class_labels):
            print(f"  {label}: {CLASS_LABEL_TO_NAME[label]}")

    return paper_to_class


def merge_embeddings_with_mag_rows(embeddings_path, paper_to_class, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    total = 0
    matched = 0
    skipped_missing_mag_label = 0

    class_counts = {}

    with open(embeddings_path, "r") as embeddings_file, open(output_path, "w") as output_file:
        for line in tqdm(embeddings_file, desc="Merging"):
            total += 1
            item = json.loads(line)

            paper_id = item["paper_id"]

            if paper_id not in paper_to_class:
                skipped_missing_mag_label += 1
                continue

            class_label = paper_to_class[paper_id]
            class_name = CLASS_LABEL_TO_NAME[class_label]

            merged_item = {
                "paper_id": paper_id,
                "class_label": class_label,
                "class_name": class_name,
                "embedding": item["embedding"],
            }

            output_file.write(json.dumps(merged_item) + "\n")

            matched += 1
            class_counts[class_label] = class_counts.get(class_label, 0) + 1

    print("Merge summary:")
    print(f"  Embedding rows read: {total}")
    print(f"  Embedding rows matched to filtered MAG rows: {matched}")
    print(f"  Embedding rows skipped: {skipped_missing_mag_label}")
    print(f"  Output: {output_path}")

    print("Matched rows by class:")
    for class_label in sorted(class_counts):
        class_name = CLASS_LABEL_TO_NAME[class_label]
        count = class_counts[class_label]
        print(f"  {class_label:2d} | {class_name}: {count}")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings-path", default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--mag-csv-paths", nargs="+", default=DEFAULT_MAG_CSV_PATHS)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)

    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Disable filtering and keep all MAG classes.",
    )

    args = parser.parse_args()

    allowed_class_labels = None if args.all_classes else USED_CLASS_LABELS

    paper_to_class = load_mag_rows(
        csv_paths=args.mag_csv_paths,
        allowed_class_labels=allowed_class_labels,
    )

    merge_embeddings_with_mag_rows(
        embeddings_path=args.embeddings_path,
        paper_to_class=paper_to_class,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    run()
