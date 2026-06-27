import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator

def build_optimizer(model, lr):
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
    return AdamW(optimizer_grouped_parameters, lr=lr, eps=1e-8)


def build_scaler(device):
    return torch.amp.GradScaler("cuda", enabled=device == "cuda")

def build_scheduler(optimizer, total_steps, warmup_frac):
    warmup_steps = int(warmup_frac * total_steps)
    return get_linear_schedule_with_warmup(optimizer,warmup_steps,total_steps)

def save_checkpoint(model, optimizer=None, scheduler=None, scaler=None, epoch=None, step=None, next_batch=None, final=False):
    Path("checkpoints").mkdir(exist_ok=True)
    if final:
        torch.save(model.state_dict(), model.checkpoint_path)
        tqdm.write(f"saved final model: {model.checkpoint_path}")
        return
    path = f"checkpoints/{model.name}_step_{step}.ckpt"
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": step,
    }
    if next_batch is not None:
        checkpoint["next_batch"] = next_batch
    torch.save(checkpoint, path)
    tqdm.write(f"saved checkpoint: {path}")

def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])

    start_epoch = ckpt["epoch"]
    start_batch = ckpt.get("next_batch", 0)
    global_step = ckpt["global_step"]

    print(
        f"resumed from {path} "
        f"(epoch {start_epoch}, next batch {start_batch}, global_step {global_step})"
    )

    return start_epoch, start_batch, global_step

def apply_gradients(model, optimizer, scheduler, scaler, cfg, group_size):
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