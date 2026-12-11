"""Module 9 Activity text generation endpoint."""
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from LLM.inference import generate_answer
from LLM.rl_inference import generate_rl_answer

router = APIRouter(tags=["LLM"])


class LLMRequest(BaseModel):
    start_word: str = Field(min_length=1, max_length=4000, description="Question or prompt")
    length: int = Field(default=64, ge=1, le=256, description="Maximum new tokens")

    @field_validator("start_word")
    @classmethod
    def validate_question(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty")
        return value.strip()


@router.post("/generate_with_llm")
def generate_with_llm(request: LLMRequest):
    try:
        generated_text = generate_answer(request.start_word, request.length)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"generated_text": generated_text}


# Assignment 5 endpoint; the Module 9 endpoint above remains unchanged.
class RLRequest(LLMRequest):
    length: int = Field(default=96, ge=1, le=256, description="Maximum new tokens")
    mode: Literal["greedy", "sampled"] = Field(default="greedy", description="Decoding mode")


@router.post("/generate_with_rl", summary="Generate with RL V3")
def generate_with_rl(request: RLRequest):
    try:
        return generate_rl_answer(request.start_word, request.length, request.mode)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
