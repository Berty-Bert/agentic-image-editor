# Agentic Image Editor

A multi-agent image editing backend powered by **FastAPI**, **LangGraph**, and **HuggingFace** models.

## Architecture

```
POST /edit (image + prompt)
    │
    ▼
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  Vision   │ ──▶ │ Planner  │ ──▶ │  Editor  │ ──▶ │  Critic  │
│ (caption) │     │ (plan)   │     │ (pix2pix)│     │ (eval)   │
└──────────┘     └──────────┘     └──────────┘     └────┬─────┘
                                       ▲                │
                                       └── retry (max 1)┘
```

**Models used:**
| Role | Model |
|------|-------|
| Vision/Caption | `Salesforce/blip-image-captioning-base` |
| Image Editing | `timbrooks/instruct-pix2pix` |
| LLM (Planner + Critic) | `google/flan-t5-base` |

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Models are downloaded automatically on first use from HuggingFace Hub.

## API Endpoints

### `POST /edit`
Submit an image editing job.

**Form data:**
- `image` (file): Image to edit
- `prompt` (string): Natural language edit instruction

```bash
curl -X POST http://localhost:8000/edit \
  -F "image=@photo.jpg" \
  -F "prompt=make the sky more vibrant and blue"
```

### `GET /job/{job_id}`
Get full job details including agent outputs and image paths.

```bash
curl http://localhost:8000/job/<job_id>
```

### `GET /history`
List all past editing jobs.

```bash
curl http://localhost:8000/history
```

### `GET /docs`
Interactive Swagger UI for testing endpoints.

## Project Structure

```
agentic_image_editor/
├── app/
│   ├── main.py            # FastAPI app + startup
│   ├── config.py          # Settings & paths
│   ├── database.py        # SQLite + SQLAlchemy setup
│   ├── models.py          # DB models (Job, AgentOutput, Image)
│   ├── schemas.py         # Pydantic response schemas
│   ├── routes.py          # API endpoints
│   ├── agents/
│   │   ├── pipeline.py    # LangGraph workflow orchestration
│   │   ├── planner.py     # Planner agent
│   │   ├── vision.py      # Vision/captioning agent
│   │   ├── editor.py      # Image editing step
│   │   └── critic.py      # Quality critic agent
│   └── services/
│       └── hf_models.py   # HuggingFace model loading & inference
├── uploads/               # Uploaded images (auto-created)
├── outputs/               # Edited images (auto-created)
├── requirements.txt
└── README.md
```

## SQLite Schema

**jobs** — Tracks each editing request
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT PK | UUID |
| status | TEXT | pending / processing / completed / failed |
| user_prompt | TEXT | Original user instruction |
| created_at | DATETIME | — |
| updated_at | DATETIME | — |

**agent_outputs** — Logs from each agent step
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto |
| job_id | TEXT FK | → jobs.id |
| agent_name | TEXT | vision / planner / editor / critic |
| output_text | TEXT | Agent output |

**images** — Original and edited image references
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto |
| job_id | TEXT FK | → jobs.id |
| image_type | TEXT | original / edited |
| file_path | TEXT | Path on disk |

## Notes

- First request will be slow as models download (~2-3 GB total)
- GPU (CUDA) is used automatically if available; falls back to CPU
- InstructPix2Pix works best with clear, specific edit instructions
- Max 1 retry loop if the critic agent determines the edit didn't match intent
