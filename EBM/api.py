
from fastapi import APIRouter
from fastapi.responses import Response

from EBM.ebm_inference import generate_ebm_image


router = APIRouter(
    prefix="/ebm",
    tags=["Energy Model"]
)


@router.get("/generate")
def ebm_generate():
    image_bytes = generate_ebm_image()

    return Response(
        content=image_bytes,
        media_type="image/png"
    )
