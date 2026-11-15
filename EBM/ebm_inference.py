import torch
from functools import lru_cache
from pathlib import Path
from io import BytesIO
from PIL import Image

from EBM.ebm_model import EnergyModel, sample_langevin


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "energy_model.pth"
)

# 训练时保存下来的 replay buffer 片段（可选）
BUFFER_PATH = (
    Path(__file__).resolve().parent
    / "energy_buffer.pt"
)


@lru_cache(maxsize=1)
def load_model():
    model = EnergyModel()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    return model


@lru_cache(maxsize=1)
def load_buffer():
    if BUFFER_PATH.exists():
        return torch.load(
            BUFFER_PATH,
            map_location="cpu",
            weights_only=True
        )
    return None


def generate_ebm_image():
    model = load_model()
    buffer = load_buffer()

    if buffer is not None:
        # 从训练时已经收敛过的链出发，再跑 100 步（Du & Mordatch 的做法）
        index = torch.randint(0, buffer.size(0), (1,))
        images = buffer[index].clone()
        steps = 100
    else:
        # 没有 buffer 文件时从均匀噪声开始，需要更长的链
        images = torch.rand(1, 3, 32, 32) * 2 - 1
        steps = 300

    # Input gradients must remain enabled
    with torch.enable_grad():
        generated = sample_langevin(
            model,
            images,
            steps=steps,
            step_size=10.0,
            noise_scale=0.005
        )

    image_tensor = (
        (generated[0].detach().clamp(-1, 1) + 1)
        / 2
    )

    image_array = (
        image_tensor.permute(1, 2, 0)
        .mul(255)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )

    image = Image.fromarray(image_array)

    buffer_bytes = BytesIO()
    image.save(buffer_bytes, format="PNG")

    return buffer_bytes.getvalue()