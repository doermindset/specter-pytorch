import argparse
import itertools
import random
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

import config_scicse
import wandb
from SciCSEDataset import SciCSEDataset, scicse_collate_fn
from loss import InfoNCELoss
from models.scicse import SciCSE

load_dotenv()

global_step = 0

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, next_batch, step):
    Path("checkpoints").mkdir(exist_ok=True)
    path = f"checkpoints/{model.name}_step_{step}.ckpt"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "next_batch": next_batch,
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
    start_batch = ckpt.get("next_batch", 0)
    print(
        f"resumed from {path} "
        f"(epoch {start_epoch}, next batch {start_batch}, global_step {global_step})"
    )
    return start_epoch, start_batch


def train(model, data_loader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch, cfg, start_batch=0):
    global global_step

    model.train()
    remaining_batches = itertools.islice(data_loader, start_batch, None)
    pbar = tqdm(remaining_batches, total=batches_per_epoch, initial=start_batch)
    losses = []
    last_ckpt = global_step // cfg.CHECKPOINT_EVERY

    for batch_idx, batch in enumerate(pbar, start=start_batch):
        inputs, negative_mask = batch
        inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
        negative_mask = negative_mask.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            h1 = model(**inputs)
            h2 = model(**inputs)
            loss = criterion(h1, h2, negative_mask)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)

        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= scale_before:
            scheduler.step()

        losses.append(loss.item())
        global_step += inputs["input_ids"].size(0) // 3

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
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                batch_idx + 1,
                global_step,
            )


def val(model, val_dataloader, criterion, device, epoch, cfg):
    global global_step

    model.train()
    pbar = tqdm(val_dataloader, total=cfg.VAL_SIZE // cfg.BATCH_SIZE)
    losses = []

    with torch.no_grad():
        for batch in pbar:
            inputs, negative_mask = batch
            inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
            negative_mask = negative_mask.to(device, non_blocking=True)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                h1 = model(**inputs)
                h2 = model(**inputs)
                loss = criterion(h1, h2, negative_mask)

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
    parser.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    args = parser.parse_args()

    cfg = config_scicse

    set_seed(cfg.SEED)
    generator = torch.Generator()
    generator.manual_seed(cfg.SEED)

    train_dataset = SciCSEDataset(file_path="data/train_converted.pkl", size=cfg.TRAIN_SIZE)
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator, collate_fn=scicse_collate_fn)

    val_dataset = SciCSEDataset(file_path="data/val_converted.pkl", size=cfg.VAL_SIZE)
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=False, pin_memory=True, generator=generator, collate_fn=scicse_collate_fn)

    temperature = cfg.TEMPERATURE
    criterion = InfoNCELoss(temperature=temperature)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SciCSE().to(device)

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
    total_steps = batches_per_epoch * cfg.EPOCHS
    warmup_steps = int(cfg.WARMUP_FRAC * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    start_batch = 0
    if args.resume:
        start_epoch, start_batch = load_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
        )

    wandb.init(
        project=cfg.WANDB_PROJECT,
        mode="offline",
        config={
            "model": model.name,
            "lr": cfg.LR,
            "epochs": cfg.EPOCHS,
            "batch_size": cfg.BATCH_SIZE,
            "effective_batch": cfg.BATCH_SIZE * 3,
            "grad_clip": cfg.GRAD_CLIP,
            "warmup_frac": cfg.WARMUP_FRAC,
            "total_steps": total_steps,
            "temperature": criterion.temperature,
        },
    )

    for epoch in range(start_epoch, cfg.EPOCHS):
        train(model, train_dataloader, optimizer, scheduler, criterion, scaler, device, epoch, batches_per_epoch, cfg, start_batch=start_batch if epoch == start_epoch else 0)
        start_batch = 0
        val(model, val_dataloader, criterion, device, epoch, cfg)
    wandb.finish()

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), model.checkpoint_path)


if __name__ == "__main__":
    run()
