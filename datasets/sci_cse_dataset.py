import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from config.config import MODEL_TOKENIZERS


class SciCSEDataset(Dataset):
    def __init__(self, file_path: Path, setup: str = "train") -> None:
        self.file_path = Path(file_path)
        self.setup = setup
        if self.setup == "test":
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_TOKENIZERS["scibert"])
            self.records = self._load_test_records()
        else:
            self.records = self._load_scicse_records()

    def _load_scicse_records(self):
        records = []
        with open(self.file_path, "rb") as f:
            unpickler = pickle.Unpickler(f)
            while True:
                try:
                    records.append(unpickler.load())
                except EOFError:
                    break
        return records

    def _load_test_records(self):
        with open(self.file_path, "r") as f:
            data = json.load(f)
        return list(data.items())

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        if self.setup == "test":
            paper_id, paper = record
            encoded = self.tokenizer(
                paper["title"] or "",
                paper["abstract"] or "",
                max_length=512,
                truncation=True,
                padding="max_length",
            )
            return (
                {
                    "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
                    "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
                },
                paper_id,
            )
        source = record["source_title_abstract"]
        return {
            "input_ids": torch.tensor(source["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(source["attention_mask"], dtype=torch.long),
        }