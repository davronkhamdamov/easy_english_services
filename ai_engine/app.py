"""
FastAPI REST Application for Multi-Provider AI Engine Service.
Exposes endpoints for OpenAI GPT-4o Writing Evaluation, Whisper Transcription, Gemini Speaking Evaluation, and Vocabulary Explanations.
"""

import os
import tempfile
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException, status, UploadFile, File, Form, Body
from pydantic import BaseModel, Field

from ai_service import (
    AIService, WritingEvaluation, VocabularyExplanation, SpeakingEvaluation,
    SentenceBuilderEvaluation, EducationalMemorySynthesis
)

logger = logging.getLogger("ai_service_app")

app = FastAPI(
    title="Easy IELTS Python AI Engine Microservice",
    description="Python AI Service using OpenAI GPT-4o, Whisper, Gemini API, and Google Antigravity SDK",
    version="1.0.0"
)

ai_engine = AIService()


class WritingRequest(BaseModel):
    essay_text: str = Field(..., description="Student essay response")
    task_type: str = Field(default="Task 2", description="Task 1 or Task 2")
    prompt: str = Field(default="", description="IELTS prompt text")


class VocabRequest(BaseModel):
    word: str
    context_sentence: Optional[str] = ""


class SpeakingRequest(BaseModel):
    part: int = Field(default=1, description="IELTS Speaking Part (1, 2, or 3)")
    prompt: str = Field(default="", description="Speaking prompt text")
    transcript: Optional[str] = Field(default=None, description="Pre-transcribed text if available")
    audio_filepath: Optional[str] = Field(default=None, description="Path to audio file if already uploaded")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "easy_ielts_python_ai_engine"}


@app.post("/v1/ai/evaluate-writing", response_model=WritingEvaluation)
def evaluate_writing(req: WritingRequest):
    if not req.essay_text.strip():
        raise HTTPException(status_code=400, detail="Essay text cannot be empty.")
    return ai_engine.evaluate_writing(req.essay_text, req.task_type, req.prompt)


@app.post("/v1/ai/explain-vocabulary", response_model=VocabularyExplanation)
def explain_vocabulary(req: VocabRequest):
    return ai_engine.explain_vocabulary(req.word, req.context_sentence)


@app.post("/v1/ai/evaluate-speaking", response_model=SpeakingEvaluation)
async def evaluate_speaking(
    file: Optional[UploadFile] = File(None),
    part: Optional[int] = Form(None),
    prompt: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None),
    body: Optional[SpeakingRequest] = Body(None)
):
    audio_path = None
    req_part = 1
    req_prompt = ""
    req_transcript = None

    if body:
        req_part = body.part
        req_prompt = body.prompt
        req_transcript = body.transcript
        audio_path = body.audio_filepath

    if part is not None:
        req_part = part
    if prompt is not None:
        req_prompt = prompt
    if transcript is not None:
        req_transcript = transcript

    if file:
        temp_dir = tempfile.gettempdir()
        file_ext = os.path.splitext(file.filename or "")[1] or ".wav"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext, dir=temp_dir)
        content = await file.read()
        temp_file.write(content)
        temp_file.close()
        audio_path = temp_file.name

    try:
        res = ai_engine.evaluate_speaking(
            audio_filepath=audio_path,
            transcript_text=req_transcript,
            part=req_part,
            prompt=req_prompt
        )
        return res
    finally:
        if file and audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except Exception as e:
                logger.warning(f"Failed to remove temp audio file: {e}")


class SentenceBuilderRequest(BaseModel):
    target_word: str
    user_sentence: str


class AICoachRequest(BaseModel):
    user_id: Optional[str] = ""
    user_profile: dict = Field(default_factory=dict)
    mistake_history: list = Field(default_factory=list)
    vocab_mastery: Optional[list] = Field(default_factory=list)
    test_results: Optional[list] = Field(default_factory=list)
    practice_attempts: Optional[list] = Field(default_factory=list)


@app.post("/v1/ai/evaluate-sentence-builder", response_model=SentenceBuilderEvaluation)
def evaluate_sentence_builder(req: SentenceBuilderRequest):
    return ai_engine.evaluate_sentence_builder(req.target_word, req.user_sentence)


@app.post("/v1/ai/synthesize-memory", response_model=EducationalMemorySynthesis)
def synthesize_memory(req: AICoachRequest):
    return ai_engine.synthesize_educational_memory(
        user_profile=req.user_profile,
        mistake_history=req.mistake_history,
        vocab_mastery=req.vocab_mastery,
        test_results=req.test_results,
        practice_attempts=req.practice_attempts
    )


@app.post("/v1/ai/generate-ai-coach-plan")
def generate_ai_coach_plan(req: AICoachRequest):
    return ai_engine.generate_ai_coach_plan(
        user_profile=req.user_profile,
        mistake_history=req.mistake_history,
        vocab_mastery=req.vocab_mastery,
        test_results=req.test_results,
        practice_attempts=req.practice_attempts
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

