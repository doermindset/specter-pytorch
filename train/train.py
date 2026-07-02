import argparse
import itertools
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

import wandb
from datasets.semantic_scholar_dataset import SemanticScholarDataset
from config import config_specter, config_specter_bert
from losses.triplet_loss import TripletLoss
from models.specter import Specter
from models.specter_bert import SpecterBert
from utils.training_utils import save_checkpoint, set_seed, load_checkpoint, build_optimizer, make_generator, apply_gradients

load_dotenv()

global_step = 0

def get_config(model_name):
    if model_name == "specter":
        return config_specter
    if model_name == "specter_bert":
        return config_specter_bert
    raise ValueError(f"Unknown model: {model_name}")

def get_model(model_name):
    if model_name == "specter":
        return Specter()
    if model_name == "specter_bert":
        return SpecterBert()
    raise ValueError(f"Unknown model: {model_name}")

def train(model, data_loader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch, cfg, start_batch=0):
    global global_step
    model.train()
    remaining_batches = itertools.islice(data_loader, start_batch, None)
    pbar = tqdm(remaining_batches, total=batches_per_epoch, initial=start_batch)
    losses = []
    optimizer.zero_grad()
    last_ckpt = global_step // cfg.CHECKPOINT_EVERY
    accum_count = 0
    for batch_idx, batch in enumerate(pbar, start=start_batch):
        batch = tuple({k: v.to(device) for k, v in d.items()} for d in batch)
        batch_size = next(iter(batch[0].values())).size(0)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            source_embeddings = model(**batch[0])
            pos_embeddings = model(**batch[1])
            neg_embeddings = model(**batch[2])
            loss = criterion(source_embeddings, pos_embeddings, neg_embeddings)

        scaler.scale(loss / cfg.ACCUMULATION_STEPS).backward()
        accum_count += 1

        if accum_count == cfg.ACCUMULATION_STEPS:
            apply_gradients(model, optimizer, scheduler, scaler, cfg, accum_count)
            accum_count = 0

        losses.append(loss.item())
        global_step += batch_size
        wandb.log({
            "train/avg_loss": sum(losses) / len(losses),
            "train/lr": scheduler.get_last_lr()[0],
            "epoch": epoch,
        }, step=global_step)
        pbar.set_description(
            f"loss - {loss.item():.4f} avg - {sum(losses) / len(losses):.4f} lr - {scheduler.get_last_lr()[0]:.2e}"
        )

        if accum_count == 0 and global_step // cfg.CHECKPOINT_EVERY > last_ckpt:
            last_ckpt = global_step // cfg.CHECKPOINT_EVERY
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, global_step, next_batch=batch_idx + 1)

    if accum_count > 0:
        apply_gradients(model, optimizer, scheduler, scaler, cfg, accum_count)


def val(model, val_dataloader, criterion, device, epoch,cfg):
    model.eval()
    pbar = tqdm(val_dataloader, total=cfg.VAL_SIZE // cfg.BATCH_SIZE)
    losses = []
    with torch.no_grad():
        for batch in pbar:
            batch = tuple({k: v.to(device) for k, v in d.items()} for d in batch)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                source_embeddings = model(**batch[0])
                pos_embeddings = model(**batch[1])
                neg_embeddings = model(**batch[2])
                loss = criterion(source_embeddings, pos_embeddings, neg_embeddings)
            losses.append(loss.item())
            pbar.set_description(
                f"val loss - {loss.item():.4f} val avg loss - {sum(losses) / len(losses):.4f}"
            )
    wandb.log({
        "val/avg_loss": sum(losses) / len(losses),
        "epoch": epoch,
    }, step=global_step)


def run():
    global global_step
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["specter", "specter_bert"], required=False, default="specter")
    parser.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    args = parser.parse_args()

    cfg = get_config(args.model)

    set_seed(cfg.SEED)
    generator = make_generator(cfg.SEED)

    # SemanticScholarDataset is an IterableDataset (no __len__ and __getitem__).
    # Data is streamed batch by batch because the full dataset does not fit in RAM, so shuffle must be False.
    train_dataset = SemanticScholarDataset(file_path="data/train_converted.pkl", size=cfg.TRAIN_SIZE, model=args.model)
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator)

    val_dataset = SemanticScholarDataset(file_path="data/val_converted.pkl", size=cfg.VAL_SIZE, model=args.model)
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator)

    criterion = TripletLoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(args.model).to(device)

    optimizer = build_optimizer(model, lr=cfg.LR)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    batches_per_epoch = math.ceil(cfg.TRAIN_SIZE / cfg.BATCH_SIZE)
    updates_per_epoch = math.ceil(batches_per_epoch / cfg.ACCUMULATION_STEPS)
    total_steps = updates_per_epoch * cfg.EPOCHS
    warmup_steps = int(cfg.WARMUP_FRAC * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    start_batch = 0
    if args.resume:
        start_epoch, start_batch, global_step = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device)

    wandb.init(
        project=cfg.WANDB_PROJECT,
        mode="offline",
        config={
            "model": model.name,
            "lr": cfg.LR,
            "epochs": cfg.EPOCHS,
            "batch_size": cfg.BATCH_SIZE,
            "accumulation_steps": cfg.ACCUMULATION_STEPS,
            "effective_batch": cfg.BATCH_SIZE * cfg.ACCUMULATION_STEPS,
            "grad_clip": cfg.GRAD_CLIP,
            "warmup_frac": cfg.WARMUP_FRAC,
            "total_steps": total_steps,
            "margin": criterion.margin,
        },
    )

    for epoch in range(start_epoch, cfg.EPOCHS):
        train(model, train_dataloader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch, cfg, start_batch=start_batch if epoch == start_epoch else 0)
        start_batch = 0
        val(model, val_dataloader, criterion, device, epoch, cfg)
    wandb.finish()

    save_checkpoint(model=model, final=True)

if __name__ == "__main__":
    run()