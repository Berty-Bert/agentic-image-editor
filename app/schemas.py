from datetime import datetime
from pydantic import BaseModel


class JobCreate(BaseModel):
    user_prompt: str


class AgentOutputResponse(BaseModel):
    agent_name: str
    output_text: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ImageResponse(BaseModel):
    image_type: str
    file_path: str
    created_at: datetime

    model_config = {"from_attributes": True}


class JobResponse(BaseModel):
    id: str
    status: str
    user_prompt: str
    created_at: datetime
    updated_at: datetime
    agent_outputs: list[AgentOutputResponse] = []
    images: list[ImageResponse] = []

    model_config = {"from_attributes": True}


class JobSummary(BaseModel):
    id: str
    status: str
    user_prompt: str
    created_at: datetime

    model_config = {"from_attributes": True}
