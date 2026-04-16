"""Vision agent: analyzes uploaded image via captioning."""

from PIL import Image

from app.services.hf_models import caption_image


def run_vision(image: Image.Image) -> str:
    return caption_image(image)
