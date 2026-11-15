
import torch
from functools import lru_cache
from pathlib import Path
from io import BytesIO
from PIL import Image

from Diffusion.diffusion_model import (
    DiffusionModel,
    DiffusionScheduler,
    sample_diffusion
)


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "diffusion_model.pth"
)


@lru_cache(maxsize=1)
def load_model():
    model = DiffusionModel()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    return model


def generate_diffusion_image():
    model = load_model()

    scheduler = DiffusionScheduler(
        steps=100,
        device="cpu"
    )

    generated = sample_diffusion(
        model,
        scheduler,
        batch_size=1,
        device="cpu"
    )

    image_tensor = (
        (generated[0].clamp(-1, 1) + 1) / 2
    )

    image_array = (
        image_tensor.permute(1, 2, 0)
        .mul(255)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )

    image = Image.fromarray(image_array)

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()
