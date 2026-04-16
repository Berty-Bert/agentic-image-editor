"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routes import router
from app.config import UPLOAD_DIR, OUTPUT_DIR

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


@app.get("/")
def root():
    return {"message": "Agentic Image Editor API", "docs": "/docs"}
