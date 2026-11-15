import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Conv -> GN -> SiLU -> (+time) -> Conv -> GN -> SiLU，带残差连接。"""

    def __init__(self, channels, time_dim=128):
        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.time_proj = nn.Linear(time_dim, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x, time_embedding):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time_proj(time_embedding)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return x + h


class DiffusionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, 128)
        )

        self.start = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU()
        )
        self.block0 = ResBlock(64)              # 32x32

        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU()
        )
        self.block1 = ResBlock(128)             # 16x16

        self.down2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU()
        )

        self.middle = ResBlock(128)             # 8x8
        self.middle2 = ResBlock(128)

        self.up1 = nn.ConvTranspose2d(
            128, 128, 4, stride=2, padding=1
        )
        self.up_block1 = ResBlock(128)          # 16x16

        self.up2 = nn.ConvTranspose2d(
            128, 64, 4, stride=2, padding=1
        )
        self.up_block0 = ResBlock(64)           # 32x32

        self.finish = nn.Conv2d(
            64, 3, 3, padding=1
        )

    def forward(self, x, t):
        half = 32

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=x.device)
            / half
        )

        angles = t.float()[:, None] * frequencies[None]

        embedding = torch.cat(
            [angles.sin(), angles.cos()],
            dim=1
        )

        time_embedding = self.time_mlp(embedding)

        # 原版只在 bottleneck 加了一次时间信息；现在每一层都加
        h0 = self.block0(self.start(x), time_embedding)
        h1 = self.block1(self.down1(h0), time_embedding)
        h2 = self.down2(h1)

        h = self.middle(h2, time_embedding)
        h = self.middle2(h, time_embedding)

        h = self.up_block1(F.silu(self.up1(h) + h1), time_embedding)
        h = self.up_block0(F.silu(self.up2(h) + h0), time_embedding)

        return self.finish(h)


class DiffusionScheduler:
    def __init__(self, steps=100, device="cpu"):
        self.steps = steps

        # 原来的 linspace(0.0001, 0.02) 是给 1000 步设计的。
        # 只用 100 步时，最后一步 alpha_bar ≈ 0.36，x_T 里还残留 60% 原图，
        # 但采样却从纯高斯噪声开始 —— 训练和采样不匹配，生成结果会很差。
        # 按 1000/steps 缩放后，alpha_bar_T ≈ 2e-5，x_T 基本就是纯噪声。
        scale = 1000 / steps

        self.betas = torch.linspace(
            0.0001 * scale, 0.02 * scale, steps, device=device
        )

        self.alphas = 1 - self.betas

        self.alpha_bars = torch.cumprod(
            self.alphas, dim=0
        )

    def add_noise(self, images, noise, t):
        alpha_bar = self.alpha_bars[t].view(
            -1, 1, 1, 1
        )

        return (
            alpha_bar.sqrt() * images
            + (1 - alpha_bar).sqrt() * noise
        )


@torch.no_grad()
def sample_diffusion(
    model,
    scheduler,
    batch_size=4,
    device="cpu"
):
    model.eval()

    x = torch.randn(
        batch_size, 3, 32, 32, device=device
    )

    for i in range(scheduler.steps - 1, -1, -1):
        t = torch.full(
            (batch_size,),
            i,
            device=device,
            dtype=torch.long
        )

        predicted_noise = model(x, t)

        alpha = scheduler.alphas[i]
        alpha_bar = scheduler.alpha_bars[i]
        beta = scheduler.betas[i]

        mean = (
            x - beta / (1 - alpha_bar).sqrt()
            * predicted_noise
        ) / alpha.sqrt()

        if i > 0:
            alpha_bar_previous = (
                scheduler.alpha_bars[i - 1]
            )

            variance = (
                beta * (1 - alpha_bar_previous)
                / (1 - alpha_bar)
            )

            x = (
                mean
                + variance.sqrt()
                * torch.randn_like(x)
            )
        else:
            x = mean

    return x.clamp(-1, 1)


if __name__ == "__main__":
    model = DiffusionModel()

    x = torch.randn(4, 3, 32, 32)
    t = torch.tensor([1, 2, 3, 4])

    output = model(x, t)

    print("Input:", x.shape)
    print("Output:", output.shape)

    assert output.shape == x.shape

    print("Diffusion architecture test passed!")