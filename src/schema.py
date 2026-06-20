"""Typed output schema — the model is forced to return this shape."""
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str = Field(description="Source document filename the snippet came from.")
    snippet: str = Field(description="Exact text from the context that supports the answer.")


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Answer grounded strictly in the provided context.")
    citations: list[Citation] = Field(
        default_factory=list, description="Sources supporting the answer."
    )
    grounded: bool = Field(
        description="True only if the answer is fully supported by the provided context."
    )
