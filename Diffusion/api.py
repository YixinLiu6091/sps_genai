
from fastapi import APIRouter
from fastapi.responses import Response

from Diffusion.diffusion_inference import (
    generate_diffusion_image
)


router = APIRouter(
    prefix="/diffusion",
    tags=["Diffusion Model"]
)


@router.get("/generate")
def diffusion_generate():
    image_bytes = generate_diffusion_image()

    return Response(
        content=image_bytes,
        media_type="image/png"
    )
