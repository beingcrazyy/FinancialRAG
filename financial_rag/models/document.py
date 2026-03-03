from datetime import datetime
from uuid import uuid4
from typing import Dict, Any
from pydantic import BaseModel, Field


class Document(BaseModel):
    """
    Core internal document model.
    This is the central domain contract of the system.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    page_content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    source_type: str