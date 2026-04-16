import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
DATABASE_URL = f"sqlite:///{BASE_DIR / 'agentic_editor.db'}"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# HuggingFace model IDs
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
EDIT_MODEL = "timbrooks/instruct-pix2pix"
LLM_MODEL = "google/flan-t5-base"

# Agent settings
MAX_RETRIES = 1
