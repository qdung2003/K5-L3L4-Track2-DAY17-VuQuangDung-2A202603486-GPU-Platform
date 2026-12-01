"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)

Note: from tag "gpuprep" on, loaders yield raw uint8 32x32 images; resize + normalise run on
the GPU inside train_one_epoch / infer_step. `run.py s1 profile` feeds loader batches straight
into the model, so it only applies to the baseline code (which is what it is meant to profile).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64          # tag "batch": 16 -> 64, more work per kernel launch; 156 steps/epoch keeps the loss guard safe
INFER_BATCH = 256        # tag "batch": 16 -> 256, inference has no loss to protect
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Tag "gpuprep": keep the raw images as ONE uint8 tensor (N, 3, 32, 32).
    Baseline did PIL resize + ToTensor + Normalize per image on the 2 Colab vCPUs (60 % of
    inference time was outside the model). Now the CPU only slices batches; the GPU resizes."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class BatchLoader:
    """Yields whole (x_uint8, y) batches by slicing the tensor: no per-image Python work,
    and uint8 crosses PCIe at 1/4 the bytes of float32 (and 1/4 the pixels of a 64x64 crop)."""

    def __init__(self, dataset: ParcelImages, batch_size: int, shuffle: bool):
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        idx = torch.randperm(n) if self.shuffle else None
        pin = torch.cuda.is_available()   # tag "pin": page-locked host memory -> async DMA copy
        for i in range(0, n, self.batch_size):
            if idx is None:
                x, y = self.dataset.x[i:i + self.batch_size], self.dataset.y[i:i + self.batch_size]
            else:
                j = idx[i:i + self.batch_size]
                x, y = self.dataset.x[j], self.dataset.y[j]
            yield (x.pin_memory(), y.pin_memory()) if pin else (x, y)


_NORM: dict = {}


def prep(x: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 3, 32, 32) already on the device -> normalised float (B, 3, 64, 64).

    Reproduces the PIL reference so predictions do not move:
      * PIL BILINEAR when enlarging == bilinear with align_corners=False;
      * PIL resizes in two passes, horizontal then vertical, storing uint8 after each pass
        and rounding half up -> do the same: width pass, floor(v + .5), height pass, floor(v + .5)."""
    key = x.device
    if key not in _NORM:   # cache: building the constants every batch would copy host->device each time
        _NORM[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1) * 255,
                      torch.tensor(STD, device=x.device).view(1, 3, 1, 1) * 255)
    mean, std = _NORM[key]
    h = x.shape[-2]
    x = F.interpolate(x.float(), size=(h, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = (x + 0.5).floor_().clamp_(0, 255)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = (x + 0.5).floor_().clamp_(0, 255)
    # tag "chlast": hand the convs NHWC input, the layout fp16 tensor-core kernels want
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model() -> torch.nn.Module:
    # tag "chlast": NHWC weights; without fp16 this usually does not help, with tensor cores it can
    return torchvision.models.resnet18(num_classes=10).to(memory_format=torch.channels_last)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return BatchLoader(ParcelImages("train"), BATCH_SIZE, shuffle=True)


def infer_loader():
    return BatchLoader(ParcelImages("test"), INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    # tag "amp": fp16 matmul/conv on the T4 tensor cores; weights and the optimizer stay fp32.
    # GradScaler multiplies the loss so small fp16 gradients do not underflow to zero.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = prep(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        # tag "sync": .item() every step made the CPU wait for the GPU before it could queue the next
        # step. Keep losses on the GPU; sync only for the log line every 100 steps and once at the end.
        losses.append(loss.detach())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    # tag "amp": serve in fp16 (tensor cores, half the memory traffic); CPU keeps fp32
    return model.half() if device.type == "cuda" else model


@torch.no_grad()
def infer_step(model, x):
    return model(prep(x).to(next(model.parameters()).dtype))
