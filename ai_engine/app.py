"""
FastAPI REST Application for Multi-Provider AI Engine Service.
Exposes endpoints for OpenAI GPT-4o Writing Evaluation, Whisper Transcription,
Z.AI GLM-5.3 Evaluation/Chat/Search, Gemini Speaking Evaluation, and Vocabulary Explanations.
"""

import hmac
import os
from contextlib import asynccontextmanager
import tempfile
import logging
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Request, status, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as FormUploadFile

from ai_service import (
    AIService, WritingEvaluation, VocabularyExplanation, SpeakingEvaluation,
    SentenceBuilderEvaluation, EducationalMemorySynthesis,
    ZAIChatMessage, ZAIChatResponse
)
from sentence_builder import SentenceBuilderUnavailable
from writing import WritingUnavailable

logger = logging.getLogger("ai_service_app")

app = FastAPI(
    title="Easy English AI Engine Microservice",
    description="Python AI Service integrating OpenAI GPT-4o, Whisper, Z.AI (GLM-5.3), Gemini API, and Google Antigravity SDK",
    version="1.1.0"
)

ai_engine = AIService()
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_SECONDS = 180
AUDIO_FORMATS = {
    ".aac": "aac",
    ".flac": "flac",
    ".m4a": "mov",
    ".mp3": "mp3",
    ".mp4": "mov",
    ".ogg": "ogg",
    ".wav": "wav",
    ".webm": "matroska",
}



@app.middleware("http")
async def require_engine_key(request: Request, call_next):
    secret = os.environ.get("AI_ENGINE_SECRET", "")
    if secret and request.url.path != "/health":
        supplied = request.headers.get("X-AI-Engine-Key", "")
        if not hmac.compare_digest(supplied.encode(), secret.encode()):
            return JSONResponse(status_code=401, content={"detail": "Service authentication required."})
    return await call_next(request)


def validate_audio(path):
    import av

    try:
        format_name = AUDIO_FORMATS[os.path.splitext(path)[1]]
        with av.open(path, format=format_name, options={"protocol_whitelist": "file"}) as container:
            if not container.streams.audio:
                raise ValueError("Missing audio stream.")
            if container.duration and container.duration / av.time_base > MAX_AUDIO_SECONDS:
                raise HTTPException(status_code=413, detail="Recording must be 3 minutes or shorter.")
            duration = 0.0
            for frame in container.decode(audio=0):
                duration += frame.samples / frame.sample_rate
                if duration > MAX_AUDIO_SECONDS:
                    raise HTTPException(status_code=413, detail="Recording must be 3 minutes or shorter.")
            if not duration:
                raise ValueError("Missing audio samples.")
    except HTTPException:
        raise
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise HTTPException(status_code=400, detail="Upload a valid audio recording.") from exc


@asynccontextmanager
async def uploaded_audio(file):
    if file is None:
        yield None
        return
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in AUDIO_FORMATS:
        suffix = ".wav"
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, f"recording{suffix}")
            total = 0
            with open(path, "wb") as output:
                while chunk := await file.read(64 * 1024):
                    total += len(chunk)
                    if total > MAX_AUDIO_BYTES:
                        raise HTTPException(status_code=413, detail="Recording must be 10 MiB or smaller.")
                    output.write(chunk)
            await run_in_threadpool(validate_audio, path)
            yield path
    finally:
        await file.close()



# --- Request Models ---

class WritingRequest(BaseModel):
    essay_text: Optional[str] = Field(default="", description="Student essay response")
    essay: Optional[str] = Field(default="", description="Alternative essay key")
    text: Optional[str] = Field(default="", description="Alternative text key")
    task_type: str = Field(default="Task 2", description="Task 1 or Task 2")
    prompt: str = Field(default="", description="IELTS prompt text")
    provider: Optional[str] = Field(default=None, description="Preferred AI provider ('openai', 'zai', 'gemini')")

    def get_text(self) -> str:
        return (self.essay_text or self.essay or self.text or "").strip()


class VocabRequest(BaseModel):
    word: str
    context_sentence: Optional[str] = ""
    provider: Optional[str] = Field(default=None, description="Preferred AI provider ('openai', 'zai', 'gemini')")


class SpeakingRequest(BaseModel):
    part: int = Field(default=1, ge=1, le=3, description="IELTS Speaking Part")
    prompt: str = Field(default="", description="Speaking prompt text")
    transcript: Optional[str] = Field(default=None, description="Pre-transcribed text if available")
    request_id: Optional[str] = None
    model_config = {"extra": "forbid"}


class SentenceBuilderRequest(BaseModel):
    target_word: Optional[str] = Field(default="", description="Target word")
    target: Optional[str] = Field(default="", description="Alternative target key")
    word: Optional[str] = Field(default="", description="Alternative word key")
    user_sentence: Optional[str] = Field(default="", description="User sentence")
    sentence: Optional[str] = Field(default="", description="Alternative sentence key")
    user_input: Optional[str] = Field(default="", description="Alternative user_input key")
    text: Optional[str] = Field(default="", description="Alternative text key")
    prompt: str = Field(default="", description="Exercise instructions shown to the learner")
    free_writing: bool = False
    provider: Optional[str] = Field(default=None, description="Preferred AI provider ('openai', 'zai', 'gemini')")

    def get_target(self) -> str:
        return (self.target_word or self.target or self.word or "").strip()

    def get_sentence(self) -> str:
        return (self.user_sentence or self.sentence or self.user_input or self.text or "").strip()


class ZAIChatRequest(BaseModel):
    messages: List[ZAIChatMessage] = Field(..., description="Chat message history for Z.AI AI Tutor")
    model: str = Field(default="glm-5.3-flash", description="Z.AI GLM Model name (e.g., glm-5.3-flash, glm-4, glm-4-flash)")
    use_web_search: bool = Field(default=False, description="Enable Z.AI real-time web search tool")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=2000, ge=1, le=8192, description="Maximum completion tokens")


class AICoachRequest(BaseModel):
    user_id: Optional[str] = ""
    user_profile: dict = Field(default_factory=dict)
    mistake_history: list = Field(default_factory=list)
    vocab_mastery: Optional[list] = Field(default_factory=list)
    test_results: Optional[list] = Field(default_factory=list)
    practice_attempts: Optional[list] = Field(default_factory=list)


class TranscriptionResponse(BaseModel):
    transcript: str = Field(..., description="Transcribed text from Whisper")


# --- General Endpoints ---

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "easy_english_ai_engine",
        "providers": {
            "openai": bool(ai_engine.openai_api_key),
            "zai": bool(ai_engine.zai_api_key),
            "gemini": bool(ai_engine.gemini_api_key)
        }
    }


# --- Transcription ---

@app.post("/v1/ai/transcribe-speaking", response_model=TranscriptionResponse)
@app.post("/api/v1/ai/transcribe-speaking", response_model=TranscriptionResponse)
async def transcribe_speaking(file: UploadFile = File(...)):
    """
    Transcribes uploaded speaking audio file using OpenAI Whisper API (whisper-1) or Open-Source Faster-Whisper.
    """
    async with uploaded_audio(file) as path:
        try:
            text = await run_in_threadpool(ai_engine.transcribe_speaking, path)
        except Exception as exc:
            logger.warning("Speaking transcription failed.")
            raise HTTPException(status_code=503, detail="Transcription is temporarily unavailable.") from exc
        return TranscriptionResponse(transcript=text)


@app.exception_handler(WritingUnavailable)
async def writing_unavailable(_request: Request, _exc: WritingUnavailable):
    return JSONResponse(status_code=503, content={"detail": "Writing evaluation is temporarily unavailable."})


# --- Writing Evaluation ---

@app.post("/v1/ai/evaluate-writing", response_model=WritingEvaluation)
@app.post("/api/v1/ai/evaluate-writing", response_model=WritingEvaluation)
@app.post("/api/v1/writing/evaluate", response_model=WritingEvaluation)
@app.post("/api/v1/writing/evaluate/", response_model=WritingEvaluation)
def evaluate_writing(req: WritingRequest):
    essay_content = req.get_text()
    if not essay_content:
        raise HTTPException(status_code=400, detail="Essay text cannot be empty.")
    return ai_engine.evaluate_writing(essay_content, req.task_type, req.prompt, provider=req.provider)


# --- Vocabulary Explanation ---

@app.post("/v1/ai/explain-vocabulary", response_model=VocabularyExplanation)
@app.post("/api/v1/ai/explain-vocabulary", response_model=VocabularyExplanation)
def explain_vocabulary(req: VocabRequest):
    return ai_engine.explain_vocabulary(req.word, req.context_sentence, provider=req.provider)


# --- Speaking Evaluation ---

@app.post("/v1/ai/evaluate-speaking", response_model=SpeakingEvaluation)
@app.post("/api/v1/ai/evaluate-speaking", response_model=SpeakingEvaluation)
async def evaluate_speaking(request: Request):
    async def evaluate(fields, file=None):
        try:
            payload = SpeakingRequest.model_validate(fields)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail="Invalid speaking evaluation input.") from exc

        if not file and not (payload.transcript or "").strip():
            raise HTTPException(
                status_code=400,
                detail="Neither audio_filepath nor transcript_text was provided for speaking evaluation.",
            )

        async with uploaded_audio(file) as path:
            try:
                transcript = (payload.transcript or "").strip()
                if not transcript and path:
                    transcript = await run_in_threadpool(ai_engine.transcribe_speaking, path)
                if not transcript:
                    raise HTTPException(status_code=400, detail="No speech was detected.")
                return await ai_engine.evaluate_speaking(
                    audio_filepath=None, transcript_text=transcript, part=payload.part, prompt=payload.prompt,
                )
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Speaking evaluation failed.")
                raise HTTPException(status_code=503, detail="Speaking evaluation is temporarily unavailable.") from exc

    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            fields = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid speaking evaluation input.") from exc
        return await evaluate(fields)

    async with request.form(max_files=1, max_fields=3) as form:
        file = form.get("file")
        if file is not None and not isinstance(file, FormUploadFile):
            raise HTTPException(status_code=400, detail="Upload a valid audio recording.")
        return await evaluate({key: value for key, value in form.items() if key != "file"}, file)


# --- Sentence Builder ---

@app.exception_handler(SentenceBuilderUnavailable)
async def sentence_builder_unavailable(_request: Request, _exc: SentenceBuilderUnavailable):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Sentence evaluation is temporarily unavailable."},
    )


@app.post("/v1/ai/evaluate-sentence-builder", response_model=SentenceBuilderEvaluation)
@app.post("/api/v1/ai/evaluate-sentence-builder", response_model=SentenceBuilderEvaluation)
@app.post("/api/v1/grammar/evaluate", response_model=SentenceBuilderEvaluation)
@app.post("/api/v1/grammar/evaluate/", response_model=SentenceBuilderEvaluation)
def evaluate_sentence_builder(req: SentenceBuilderRequest):
    sentence_content = req.get_sentence()
    if not sentence_content:
        raise HTTPException(status_code=400, detail="Sentence text cannot be empty.")
    return ai_engine.evaluate_sentence_builder(
        req.get_target(), sentence_content, provider=req.provider, prompt=req.prompt,
        free_writing=req.free_writing,
    )


# --- Z.AI Dedicated Endpoints ---

@app.post("/v1/ai/zai/chat", response_model=ZAIChatResponse)
@app.post("/api/v1/ai/zai/chat", response_model=ZAIChatResponse)
def zai_chat(req: ZAIChatRequest):
    """
    Chat with Z.AI GLM models (e.g., glm-5.3-flash) for IELTS tutoring, conversation, or grammar assistance with optional Web Search.
    """
    messages_payload = [{"role": m.role, "content": m.content} for m in req.messages]
    try:
        reply = ai_engine.chat_zai(
            messages=messages_payload,
            model=req.model,
            use_web_search=req.use_web_search,
            temperature=req.temperature,
            max_tokens=req.max_tokens
        )
        return ZAIChatResponse(response=reply, model=req.model, provider="z.ai")
    except Exception as e:
        logger.error(f"Z.AI chat endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/ai/zai/evaluate-writing", response_model=WritingEvaluation)
@app.post("/api/v1/ai/zai/evaluate-writing", response_model=WritingEvaluation)
def zai_evaluate_writing(req: WritingRequest):
    """
    Directly evaluates IELTS writing essay using Z.AI GLM-5.3.
    """
    essay_content = req.get_text()
    if not essay_content:
        raise HTTPException(status_code=400, detail="Essay text cannot be empty.")
    return ai_engine.evaluate_writing_zai(essay_content, req.task_type, req.prompt)


@app.post("/v1/ai/zai/explain-vocabulary", response_model=VocabularyExplanation)
@app.post("/api/v1/ai/zai/explain-vocabulary", response_model=VocabularyExplanation)
def zai_explain_vocabulary(req: VocabRequest):
    """
    Directly explains vocabulary in context using Z.AI GLM-5.3.
    """
    return ai_engine.explain_vocabulary_zai(req.word, req.context_sentence)


@app.post("/v1/ai/zai/evaluate-sentence-builder", response_model=SentenceBuilderEvaluation)
@app.post("/api/v1/ai/zai/evaluate-sentence-builder", response_model=SentenceBuilderEvaluation)
def zai_evaluate_sentence_builder(req: SentenceBuilderRequest):
    """
    Directly evaluates a sentence builder response using Z.AI GLM-5.3.
    """
    sentence_content = req.get_sentence()
    if not sentence_content:
        raise HTTPException(status_code=400, detail="Sentence text cannot be empty.")
    return ai_engine.evaluate_sentence_builder_zai(
        req.get_target(), sentence_content, prompt=req.prompt, free_writing=req.free_writing,
    )


# --- Educational Memory & AI Coach ---

@app.post("/v1/ai/synthesize-memory", response_model=EducationalMemorySynthesis)
@app.post("/api/v1/ai/synthesize-memory", response_model=EducationalMemorySynthesis)
def synthesize_memory(req: AICoachRequest):
    return ai_engine.synthesize_educational_memory(
        user_profile=req.user_profile,
        mistake_history=req.mistake_history,
        vocab_mastery=req.vocab_mastery,
        test_results=req.test_results,
        practice_attempts=req.practice_attempts
    )


@app.post("/v1/ai/generate-ai-coach-plan")
@app.post("/api/v1/ai/generate-ai-coach-plan")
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
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
