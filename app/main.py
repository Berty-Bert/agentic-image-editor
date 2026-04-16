"""FastAPI application entry point."""

import logging

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routes import router
from app.config import UPLOAD_DIR, OUTPUT_DIR



def _configure_logging() -> None:
    package_logger = logging.getLogger("agentic_image_editor")
    if package_logger.handlers:
        return  # already configured (e.g. on --reload)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False  # don't rely on root logger having handlers

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(fmt)
    package_logger.addHandler(handler)


_configure_logging()

logger = logging.getLogger("agentic_image_editor.app")

app = FastAPI(
    title="Agentic Image Editor",
    description="Multi-agent image editing pipeline using LangGraph + HuggingFace models",
    version="1.0.0",
)

app.include_router(router)

# Serve uploaded and output images as static files
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.on_event("startup")
def on_startup():
    init_db()
    logger.info("phase=startup event=database_initialized")


@app.get("/")
def root():
    return {"message": "Agentic Image Editor API", "docs": "/docs"}
