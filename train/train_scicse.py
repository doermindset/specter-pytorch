import argparse
import itertools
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
from datasets.sci_cse_dataset import SciCSEDataset
from config import config_scicse
from losses.info_nce_loss import InfoNCELoss
from models.scicse import SciCSE
from utils.training_utils import save_checkpoint, make_generator, set_seed, build_optimizer, load_checkpoint

load_dotenv()

global_step = 0

def train(model, data_loader, optimizer, scheduler, criterion, scaler, device, epoch, cfg, start_batch=0):
    global global_step

    model.train()
    remaining_batches = itertools.islice(data_loader, start_batch, None)
    pbar = tqdm(remaining_batches, total=len(data_loader), initial=start_batch)
    losses = []
    last_ckpt = global_step // cfg.CHECKPOINT_EVERY

    for batch_idx, batch in enumerate(pbar, start=start_batch):
        inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        optimizer.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            h1 = model(**inputs)
            h2 = model(**inputs)
            loss = criterion(h1, h2)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)

        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= scale_before:
            scheduler.step()

        losses.append(loss.item())
        global_step += inputs["input_ids"].size(0)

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
            save_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch, step=global_step, next_batch=batch_idx + 1)


def val(model, val_dataloader, criterion, device, epoch):
    global global_step
    model.train()
    pbar = tqdm(val_dataloader, total=len(val_dataloader))
    losses = []
    with torch.no_grad():
        for batch in pbar:
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                h1 = model(**inputs)
                h2 = model(**inputs)
                loss = criterion(h1, h2)
            losses.append(loss.item())
            pbar.set_description(f"val loss - {loss.item():.4f} val avg loss - {sum(losses) / len(losses):.4f}")

    wandb.log({
        "val/avg_loss": sum(losses) / len(losses),
        "epoch": epoch,
    }, step=global_step)


def run():
    global global_step

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    args = parser.parse_args()

    cfg = config_scicse

    set_seed(cfg.SEED)
    generator = make_generator(cfg.SEED)

    train_dataset = SciCSEDataset(file_path="data/train_scicse.pkl")
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=True, pin_memory=True, generator=generator)

    val_dataset = SciCSEDataset(file_path="data/val_scicse.pkl")
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=cfg.BATCH_SIZE, num_workers=4, shuffle=True, pin_memory=True, generator=generator)

    temperature = cfg.TEMPERATURE
    criterion = InfoNCELoss(temperature=temperature)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SciCSE().to(device)

    optimizer = build_optimizer(model, lr=cfg.LR)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    total_steps = len(train_dataloader) * cfg.EPOCHS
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
            "grad_clip": cfg.GRAD_CLIP,
            "warmup_frac": cfg.WARMUP_FRAC,
            "total_steps": total_steps,
            "temperature": criterion.temperature,
        },
    )

    for epoch in range(start_epoch, cfg.EPOCHS):
        train(model, train_dataloader, optimizer, scheduler, criterion, scaler, device, epoch, cfg, start_batch=start_batch if epoch == start_epoch else 0)
        start_batch = 0
        val(model, val_dataloader, criterion, device, epoch)
    wandb.finish()

    save_checkpoint(model=model, final=True)


if __name__ == "__main__":
    run()
