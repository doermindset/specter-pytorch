import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from SciCSEDataset import SciCSEDataset
from SematicScholarDataset import SemanticScholarDataset
from config.config import TEST_SIZE
from models.scibert import SciBert
from models.scicse import SciCSE
from models.scincl import SciNCL
from models.specter import Specter
from models.specter2 import Specter2
from models.specter_bert import SpecterBert


def load_model(model_name):
    if model_name == "scibert":
        return SciBert()

    if model_name == "specter":
        model = Specter()
        checkpoint = torch.load(model.checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)
        return model

    if model_name == "specter_bert":
        model = SpecterBert()
        checkpoint = torch.load(model.checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)
        return model

    if model_name == "scicse":
        model = SciCSE()
        checkpoint = torch.load(model.checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)
        return model

    if model_name == "specter2":
        return Specter2()

    if model_name == "scincl":
        return SciNCL()

    raise ValueError(f"Unknown model: {model_name}")

def get_test_dataset(model_name):
    if model_name == "scincl":
        return SciCSEDataset(file_path="data/embeddings/scincl.jsonl", setup="test")

    return SemanticScholarDataset(file_path="data/scidocs/paper_metadata_mag_mesh.json", size=TEST_SIZE, setup="test", model=model_name)

def get_output_path(model_name):
    if model_name == "scibert":
        return "data/embeddings/scibert.jsonl"

    if model_name == "specter":
        return "data/embeddings/specter.jsonl"

    if model_name == "specter_bert":
        return "data/embeddings/specter_bert.jsonl"

    if model_name == "specter2":
        return "data/embeddings/specter2.jsonl"

    if model_name == "scincl":
        return "data/embeddings/scincl.jsonl"

    if model_name == "scicse":
        return "data/embeddings/scicse.jsonl"

    raise ValueError(f"Unknown model: {model_name}")

def get_progress_bar(model_name, dataloader):
    if model_name == "scicse":
        return tqdm(dataloader, total=len(dataloader))

    return tqdm(dataloader, total=dataloader.dataset.size)

def generate_and_save_embeddings(model, test_dataloader, device, path):
    model.eval()
    pbar = get_progress_bar(model.name, test_dataloader)
    embeddings_list = []
    for batch in pbar:
        inputs, paper_ids = batch[0], batch[1]
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            embeddings = model(**inputs)

        embeddings = embeddings.detach().cpu().numpy()

        for embedding, paper_id in zip(embeddings, paper_ids):
            embeddings_list.append({"paper_id": paper_id, "embedding": embedding})

        if len(embeddings_list) > 1000:
            with open(path, 'a') as f:
                for item in embeddings_list:
                    f.write(json.dumps({"paper_id": item["paper_id"], "embedding": item["embedding"].tolist()}) + "\n")
            embeddings_list = []

    if embeddings_list:
        with open(path, 'a') as f:
            for item in embeddings_list:
                f.write(json.dumps({"paper_id": item["paper_id"],
                                    "embedding": item["embedding"].tolist()}) + "\n")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["scibert", "specter", "specter_bert", "specter2", "scincl","scicse"], required=False, default="specter")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    test_dataset = get_test_dataset(args.model)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, num_workers=4, shuffle=False, pin_memory=True)
    output_path = get_output_path(args.model)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if Path(output_path).exists():
        Path(output_path).unlink()

    model = load_model(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    generate_and_save_embeddings(model, test_dataloader, device, output_path)

    print(f"Saved embeddings to {output_path}")


if __name__ == "__main__":
    run()