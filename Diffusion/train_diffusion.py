import copy
import math

import torch
import torch.nn.functional as F
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from Diffusion.diffusion_model import (
    DiffusionModel,
    DiffusionScheduler,
    sample_diffusion
)


# Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "diffusion_model.pth"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# Configuration
EPOCHS = 30                 # 10 -> 30: diffusion 模型对训练时长很敏感
BATCH_SIZE = 64
LEARNING_RATE = 0.0002
DIFFUSION_STEPS = 100

# 新增超参数（只新增，不改原有变量名）
EMA_DECAY = 0.999           # 权重的指数滑动平均
WARMUP_STEPS = 1000         # 学习率线性 warmup 的步数
GRAD_CLIP = 1.0             # 梯度裁剪
WEIGHT_DECAY = 0.0          # 如需可设为 1e-4

torch.manual_seed(42)

# Dataset
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),   # 简单数据增强，CIFAR-10 左右翻转不改变语义
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

# Model
model = DiffusionModel().to(device)

# EMA 模型：用于采样和保存，生成质量通常明显好于原始权重
ema_model = copy.deepcopy(model).eval()
for p in ema_model.parameters():
    p.requires_grad_(False)

scheduler = DiffusionScheduler(
    steps=DIFFUSION_STEPS,
    device=device
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# 学习率：先线性 warmup，再 cosine 衰减到 0
TOTAL_STEPS = EPOCHS * len(loader)


def lr_lambda(step):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress_ratio = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    return 0.5 * (1.0 + math.cos(math.pi * progress_ratio))


lr_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def update_ema():
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(EMA_DECAY).add_(p.detach(), alpha=1 - EMA_DECAY)
    # BatchNorm 等的 buffer 直接复制
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


# Training
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    progress = tqdm(
        loader,
        desc=f"Diffusion Epoch {epoch+1}/{EPOCHS}"
    )

    for images, _ in progress:
        images = images.to(device)

        batch_size = images.size(0)

        t = torch.randint(
            0,
            DIFFUSION_STEPS,
            (batch_size,),
            device=device
        )

        noise = torch.randn_like(images)

        noisy_images = scheduler.add_noise(
            images, noise, t
        )

        predicted_noise = model(
            noisy_images, t
        )

        loss = F.mse_loss(
            predicted_noise,
            noise
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite diffusion loss."
            )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        lr_scheduler.step()
        update_ema()

        total_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{lr_scheduler.get_last_lr()[0]:.2e}"
        )

    average_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch+1}/{EPOCHS}, "
        f"Loss: {average_loss:.4f}"
    )

    # 保存 EMA 权重（结构和 model 完全相同，API 加载方式不用改）
    torch.save(
        {k: v.cpu() for k, v in ema_model.state_dict().items()},
        MODEL_PATH
    )

    # Save sample images every 2 epochs
    if (epoch + 1) % 2 == 0:
        model.eval()

        with torch.no_grad():
            samples = sample_diffusion(
                ema_model,          # 用 EMA 模型采样
                scheduler,
                batch_size=8,
                device=device
            ).clamp(-1, 1)

        save_image(
            samples.cpu(),
            OUTPUT_DIR / f"epoch_{epoch+1:02d}.png",
            nrow=4,
            normalize=True,
            value_range=(-1, 1)
        )

print("Finished Diffusion Training!")
print("Saved model to:", MODEL_PATH)