"""Editor step: applies edit instruction to image."""

from PIL import Image

from app.services.hf_models import edit_image


def run_editor(image: Image.Image, instruction: str) -> Image.Image:
    return edit_image(image, instruction)
