import itertools
import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info
from transformers import AutoTokenizer

from config import MODEL_TOKENIZERS


class SciCSEDataset(IterableDataset):

    def __init__(self, file_path: Path, size: int, block_size: int = 100, setup: str = "train") -> None:
        self.file_path = file_path
        self.size = size
        self.block_size = block_size
        self.setup = setup
        self.model_name = "scibert"

        if setup == "test":
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_TOKENIZERS["scibert"])

            with open(file_path, "r") as f:
                self.size = len(json.load(f))

    def _stream(self):
        if self.setup == "test":
            with open(self.file_path, "r") as f:
                data = json.load(f)
            for id, paper in data.items():
                yield id, paper
        else:
            with open(self.file_path, "rb") as f:
                unpickler = pickle.Unpickler(f)
                n = 0
                while True:
                    try:
                        obj = unpickler.load()
                    except EOFError:
                        break
                    yield obj
                    n += 1
                    if n % 2000 == 0:
                        unpickler = pickle.Unpickler(f)

    def _to_tensor(self, d):
        return {
            "input_ids": torch.tensor(d["input_ids"]),
            "attention_mask": torch.tensor(d["attention_mask"]),
        }

    def _make_item(self, data_instance):
        if self.setup == "test":
            paper_id, paper = data_instance
            encoded = self.tokenizer(
                paper["title"] or "",
                paper["abstract"] or "",
                max_length=512,
                truncation=True,
                padding="max_length",
            )
            return (
                {
                    "input_ids": torch.tensor(encoded["input_ids"]),
                    "attention_mask": torch.tensor(encoded["attention_mask"]),
                },
                paper_id,
            )

        return (
            self._to_tensor(data_instance["source_title_abstract"]),
            self._to_tensor(data_instance["pos_title_abstract"]),
            self._to_tensor(data_instance["neg_title_abstract"]),
            data_instance["source_paper_id"],
            data_instance["pos_paper_id"],
            data_instance["neg_paper_id"],
        )

    def __iter__(self):
        worker_info = get_worker_info()
        iter_end = self.size

        if worker_info is None:
            for data_instance in itertools.islice(self._stream(), iter_end):
                yield self._make_item(data_instance)
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            for i, data_instance in enumerate(itertools.islice(self._stream(), iter_end)):
                if int(i / self.block_size) % num_workers == worker_id:
                    yield self._make_item(data_instance)

def scicse_collate_fn(batch):
    source_inputs, pos_inputs, neg_inputs, source_ids, pos_ids, neg_ids = zip(*batch)

    input_keys = source_inputs[0].keys()

    inputs = {}
    for key in input_keys:
        inputs[key] = torch.stack(
            [paper[key] for paper in source_inputs]
            + [paper[key] for paper in pos_inputs]
            + [paper[key] for paper in neg_inputs],
            dim=0,
        )

    paper_ids = list(source_ids) + list(pos_ids) + list(neg_ids)

    id_to_int = {}
    encoded_ids = []

    for paper_id in paper_ids:
        encoded_id = id_to_int.setdefault(paper_id, len(id_to_int))
        encoded_ids.append(encoded_id)

    encoded_ids = torch.tensor(encoded_ids, dtype=torch.long)

    same_paper_mask = encoded_ids[:, None] == encoded_ids[None, :]

    negative_mask = ~same_paper_mask

    triplet_batch_size = len(source_ids)

    source_indices = torch.arange(triplet_batch_size)
    pos_indices = source_indices + triplet_batch_size

    negative_mask[source_indices, pos_indices] = False
    negative_mask[pos_indices, source_indices] = False

    return inputs, negative_mask