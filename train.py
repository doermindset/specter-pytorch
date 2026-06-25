import argparse
import random
import wandb
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from transformers import get_linear_schedule_with_warmup

from SematicScholarDataset import SemanticScholarDataset
from models.specter import Specter
from models.specter_bert import SpecterBert
from loss import TripletLoss

import config_specter
import config_specter_bert

from dotenv import load_dotenv
load_dotenv()

global_step = 0

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, step):
    Path("checkpoints").mkdir(exist_ok=True)
    path = f"checkpoints/{model.name}_step_{step}.ckpt"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": step,
    }, path)
    tqdm.write(f"saved checkpoint: {path}")


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    global global_step
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    global_step = ckpt["global_step"]
    start_epoch = ckpt["epoch"]
    print(f"resumed from {path} (epoch {start_epoch}, global_step {global_step})")
    return start_epoch


def train(model, data_loader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch,cfg):
    global global_step
    model.train()
    pbar = tqdm(data_loader, total=batches_per_epoch)
    losses = []
    optimizer.zero_grad()
    last_ckpt = global_step // cfg.CHECKPOINT_EVERY

    def apply_gradients(group_size):
        scaler.unscale_(optimizer)
        if group_size != cfg.ACCUMULATION_STEPS:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(cfg.ACCUMULATION_STEPS / group_size)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()
        optimizer.zero_grad()

    accum_count = 0
    for batch in pbar:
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
            apply_gradients(accum_count)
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

        if global_step // cfg.CHECKPOINT_EVERY > last_ckpt:
            last_ckpt = global_step // cfg.CHECKPOINT_EVERY
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, global_step)

    if accum_count > 0:
        apply_gradients(accum_count)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["specter", "specter_bert"], required=False, default="specter_bert")
    parser.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    args = parser.parse_args()

    cfg = get_config(args.model)

    set_seed(cfg.SEED)
    generator = torch.Generator()
    generator.manual_seed(cfg.SEED)

    train_dataset = SemanticScholarDataset(file_path="data/train_converted.pkl", size=cfg.TRAIN_SIZE, model=args.model)
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator)

    val_dataset = SemanticScholarDataset(file_path="data/val_converted.pkl", size=cfg.VAL_SIZE, model=args.model)
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator)

    criterion = TripletLoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(args.model).to(device)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=cfg.LR, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    batches_per_epoch = cfg.TRAIN_SIZE // cfg.BATCH_SIZE
    total_steps = (batches_per_epoch * cfg.EPOCHS) // cfg.ACCUMULATION_STEPS
    warmup_steps = int(cfg.WARMUP_FRAC * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device)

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
        train(model, train_dataloader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch,cfg)
        val(model, val_dataloader, criterion, device, epoch, cfg)
    wandb.finish()

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), model.checkpoint_path)


if __name__ == "__main__":
    run()