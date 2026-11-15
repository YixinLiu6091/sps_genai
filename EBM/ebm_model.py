import torch
import torch.nn as nn


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3,
                      stride=2, padding=1),
            nn.SiLU(),

            nn.Conv2d(32, 64, kernel_size=3,
                      stride=2, padding=1),
            nn.SiLU(),

            nn.Conv2d(64, 128, kernel_size=3,
                      stride=2, padding=1),
            nn.SiLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.network(x)


def sample_langevin(
    model,
    images,
    steps=20,
    step_size=10.0,
    noise_scale=0.005,
    grad_clip=0.01
):
    """
    Update input images to reduce their energy.
    Model parameters are not updated here.

    能量对单个像素的梯度非常小（约 1e-4 量级），
    所以 step_size 必须很大（~10），否则噪声项会完全盖过梯度项，
    样本就只是在做随机游走。每像素梯度先裁剪到 ±grad_clip，
    保证每步最多移动 step_size * grad_clip = 0.1，不会爆炸。
    (Du & Mordatch, 2019)
    """

    x = images.detach().clone()

    for _ in range(steps):
        x.requires_grad_(True)

        energy = model(x).sum()

        gradient = torch.autograd.grad(
            energy, x
        )[0]

        with torch.no_grad():
            if grad_clip is not None:
                gradient = gradient.clamp(-grad_clip, grad_clip)
            x = x - step_size * gradient
            x = x + noise_scale * torch.randn_like(x)
            x = x.clamp(-1, 1)

        x = x.detach()

    return x


if __name__ == "__main__":

    model = EnergyModel()

    # Test CIFAR-10 image shape
    images = torch.randn(4, 3, 32, 32)

    energy = model(images)

    print("Input shape:", images.shape)
    print("Energy shape:", energy.shape)

    # Test Langevin sampling
    samples = sample_langevin(
        model,
        images,
        steps=5
    )

    print("Sample shape:", samples.shape)

    assert energy.shape == (4, 1)
    assert samples.shape == (4, 3, 32, 32)

    print("EBM architecture test passed!")