import torch
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from EBM.ebm_model import EnergyModel, sample_langevin


# Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "energy_model.pth"
BUFFER_PATH = ROOT / "energy_buffer.pt"     # 保存一部分 replay buffer，供 API 生成时作为起点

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
EPOCHS = 10                 # 5 -> 10: EBM 需要更多轮才能学到结构
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
LANGEVIN_STEPS = 40         # 20 -> 40: 配合 replay buffer，链更长、负样本更好

# 新增超参数（只新增，不改原有变量名）
BUFFER_SIZE = 10000         # replay buffer 容量
REINIT_PROB = 0.05          # 每个 batch 中 5% 用新噪声重启，保持多样性
REG_WEIGHT = 0.1            # 0.001 -> 0.1: 防止能量值发散
DATA_NOISE = 0.005          # 给真实图片加少量噪声，平滑能量面
GRAD_CLIP = 0.1             # 梯度裁剪，稳定训练

torch.manual_seed(42)

# CIFAR-10 images normalized to [-1, 1]
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),   # 简单数据增强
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
    drop_last=True          # 保证每个 batch 大小一致，方便和 buffer 对接
)

# Model and optimizer
model = EnergyModel().to(device)
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    betas=(0.0, 0.999)      # EBM 常用设置（Du & Mordatch 2019），减少动量带来的震荡
)

# Replay buffer: 持久化的 Langevin 链（Persistent Contrastive Divergence）
replay_buffer = torch.rand(BUFFER_SIZE, 3, 32, 32, device=device) * 2 - 1


def sample_from_buffer(batch_size):
    """从 buffer 取初始点，其中一小部分重新用均匀噪声初始化。"""
    idx = torch.randint(0, BUFFER_SIZE, (batch_size,), device=device)
    samples = replay_buffer[idx].clone()
    reinit = torch.rand(batch_size, device=device) < REINIT_PROB
    samples[reinit] = torch.rand_like(samples[reinit]) * 2 - 1
    return samples, idx


# Train Energy-Based Model
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    progress = tqdm(
        loader,
        desc=f"EBM Epoch {epoch+1}/{EPOCHS}"
    )

    for real_images, _ in progress:
        real_images = real_images.to(device)

        # 给真实数据加少量噪声，避免能量面在数据点上过于尖锐
        real_images = (
            real_images + DATA_NOISE * torch.randn_like(real_images)
        ).clamp(-1, 1)

        # Start negative samples from replay buffer (instead of fresh noise)
        negative_images, buffer_idx = sample_from_buffer(
            real_images.size(0)
        )

        # Langevin sampling: update pixels, not weights
        negative_images = sample_langevin(
            model,
            negative_images,
            steps=LANGEVIN_STEPS,
            step_size=10.0,         # 0.1 -> 10: 原来梯度项比噪声小上千倍，样本根本不动
            noise_scale=0.005
        ).detach().clamp(-1, 1)

        # 把更新后的样本写回 buffer，下一次从这里继续采样
        replay_buffer[buffer_idx] = negative_images

        # Contrastive energy loss
        real_energy = model(real_images)
        fake_energy = model(negative_images)

        loss = (
            real_energy.mean()
            - fake_energy.mean()
            + REG_WEIGHT * (
                real_energy.square().mean()
                + fake_energy.square().mean()
            )
        )

        # 跳过数值异常的 batch
        if not torch.isfinite(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            gap=f"{(fake_energy.mean() - real_energy.mean()).item():.3f}"
        )

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch+1}/{EPOCHS}, "
        f"Loss: {avg_loss:.4f}"
    )

    # Save weights
    torch.save(
        model.cpu().state_dict(),
        MODEL_PATH
    )
    model.to(device)

    # 保存 1000 个 buffer 样本（约 12MB），推理时从这里起步
    torch.save(replay_buffer[:1000].cpu(), BUFFER_PATH)

    # Save generated samples
    model.eval()

    # 从 buffer 中已经"预热"的链开始，再多跑一些步，效果比纯噪声好很多
    noise, _ = sample_from_buffer(16)

    samples = sample_langevin(
        model,
        noise,
        steps=100,
        step_size=10.0,
        noise_scale=0.005
    ).detach().clamp(-1, 1)

    save_image(
        samples.cpu(),
        OUTPUT_DIR / f"epoch_{epoch+1:02d}.png",
        nrow=4,
        normalize=True,
        value_range=(-1, 1)
    )

print("Finished EBM Training!")
print("Model saved to:", MODEL_PATH)