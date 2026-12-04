"""Pydantic schemas the LLM must answer with. Validation is what makes the loops safe: a malformed reply
never crashes the graph, it falls back to a safe default (see llm.structured)."""
from typing import Literal

from pydantic import BaseModel, Field

ROUTES = ("doc_question", "follow_up", "multi_part", "small_talk", "off_topic", "ambiguous")


class Route(BaseModel):
    type: Literal["doc_question", "follow_up", "multi_part", "small_talk", "off_topic", "ambiguous"]
    reason: str = ""


class Grade(BaseModel):
    passage: int = Field(description="passage id as shown in the prompt")
    relevant: bool
    reason: str = ""


class GradeList(BaseModel):
    grades: list[Grade] = Field(default_factory=list)


class SubQueries(BaseModel):
    sub_queries: list[str] = Field(default_factory=list)


class Grounding(BaseModel):
    grounded: bool
    unsupported_sentences: list[str] = Field(default_factory=list)


class Clarification(BaseModel):
    question: str
    options: list[str] = Field(default_factory=list)
