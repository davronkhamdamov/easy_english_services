"""Stable Python interface for the AI Engine and its FastAPI handlers."""

import os
from typing import Any, Dict, List, Optional

import sentence_builder
import speaking
import vocabulary
import writing
import zai_provider
from educational_memory import EducationalMemorySynthesis, GoogleAntigravityAgent
from sentence_builder import SentenceBuilderEvaluation
from speaking import SpeakingEvaluation
from vocabulary import VocabularyExplanation
from writing import WritingEvaluation
from zai_provider import ZAIChatMessage, ZAIChatResponse

__all__ = [
    "AIService",
    "EducationalMemorySynthesis",
    "GoogleAntigravityAgent",
    "SentenceBuilderEvaluation",
    "SpeakingEvaluation",
    "VocabularyExplanation",
    "WritingEvaluation",
    "ZAIChatMessage",
    "ZAIChatResponse",
]


class AIService:
    """Holds provider configuration and the transcriber shared by API requests."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        zai_api_key: Optional[str] = None,
    ):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.zai_api_key = zai_api_key or os.getenv("ZAI_API_KEY", "")
        self._transcriber = speaking.WhisperTranscriber()

    def get_zai_client(self, *, max_retries: Optional[int] = None) -> Optional[Any]:
        return zai_provider.get_zai_client(self.zai_api_key, max_retries=max_retries)

    def chat_zai(
        self,
        messages: List[Dict[str, str]],
        model: str = "glm-5.3-flash",
        use_web_search: bool = False,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        return zai_provider.chat_zai(
            messages, model, use_web_search, temperature, max_tokens,
            get_client=self.get_zai_client,
        )

    def evaluate_writing(
        self,
        essay_text: str,
        task_type: str = "Task 2",
        prompt: str = "",
        provider: Optional[str] = None,
    ) -> WritingEvaluation:
        return writing.evaluate_writing(
            essay_text, task_type, prompt, provider,
            openai_api_key=self.openai_api_key,
            zai_api_key=self.zai_api_key,
            evaluate_with_zai=self.evaluate_writing_zai,
        )

    def evaluate_writing_zai(
        self,
        essay_text: str,
        task_type: str = "Task 2",
        prompt: str = "",
        model: str = "glm-5.3-flash",
    ) -> WritingEvaluation:
        return writing.evaluate_writing_zai(
            essay_text, task_type, prompt, model, get_client=self.get_zai_client,
        )

    def explain_vocabulary(
        self,
        word: str,
        context_sentence: str = "",
        provider: Optional[str] = None,
    ) -> VocabularyExplanation:
        return vocabulary.explain_vocabulary(
            word, context_sentence, provider,
            zai_api_key=self.zai_api_key,
            explain_with_zai=self.explain_vocabulary_zai,
        )

    def explain_vocabulary_zai(
        self,
        word: str,
        context_sentence: str = "",
        model: str = "glm-5.3-flash",
    ) -> VocabularyExplanation:
        return vocabulary.explain_vocabulary_zai(
            word, context_sentence, model, get_client=self.get_zai_client,
        )

    def evaluate_sentence_builder(
        self,
        target_word: str,
        user_sentence: str,
        provider: Optional[str] = None,
        *,
        prompt: str = "",
        free_writing: bool = False,
    ) -> SentenceBuilderEvaluation:
        return sentence_builder.evaluate_sentence_builder(
            target_word, user_sentence, provider,
            prompt=prompt,
            free_writing=free_writing,
            zai_api_key=self.zai_api_key,
            openai_api_key=self.openai_api_key,
            evaluate_with_zai=lambda: self.evaluate_sentence_builder_zai(
                target_word, user_sentence, prompt=prompt, free_writing=free_writing,
            ),
        )

    def evaluate_sentence_builder_zai(
        self,
        target_word: str,
        user_sentence: str,
        model: str = "glm-5.3-flash",
        *,
        prompt: str = "",
        free_writing: bool = False,
    ) -> SentenceBuilderEvaluation:
        return sentence_builder.evaluate_sentence_builder_zai(
            target_word, user_sentence, model, prompt=prompt,
            free_writing=free_writing,
            get_client=lambda: self.get_zai_client(max_retries=0),
        )

    def transcribe_speaking(self, audio_filepath: str) -> str:
        return self._transcriber.transcribe(audio_filepath, self.openai_api_key)

    async def evaluate_speaking(
        self,
        audio_filepath: Optional[str] = None,
        transcript_text: Optional[str] = None,
        part: int = 1,
        prompt: str = "",
    ) -> SpeakingEvaluation:
        return await speaking.evaluate_speaking(
            audio_filepath, transcript_text, part, prompt,
            gemini_api_key=self.gemini_api_key,
            transcribe=self.transcribe_speaking,
        )

    def synthesize_educational_memory(
        self,
        user_profile: Dict[str, Any],
        mistake_history: List[Dict[str, Any]],
        vocab_mastery: Optional[List[Dict[str, Any]]] = None,
        test_results: Optional[List[Dict[str, Any]]] = None,
        practice_attempts: Optional[List[Dict[str, Any]]] = None
    ) -> EducationalMemorySynthesis:
        """
        Synthesizes long-term educational memory using Google Antigravity SDK Agent (google.antigravity.Agent).
        """
        agent = GoogleAntigravityAgent(agent_id="antigravity-educational-memory-agent", model="gemini-1.5-pro")
        return agent.synthesize_educational_memory(
            user_profile=user_profile,
            mistake_history=mistake_history,
            vocab_mastery=vocab_mastery,
            test_results=test_results,
            practice_attempts=practice_attempts
        )

    def generate_ai_coach_plan(
        self,
        user_profile: Dict[str, Any],
        mistake_history: List[Dict[str, Any]],
        vocab_mastery: Optional[List[Dict[str, Any]]] = None,
        test_results: Optional[List[Dict[str, Any]]] = None,
        practice_attempts: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Orchestrates long-term learning memory and adaptive remediation plan using Google Antigravity SDK.
        """
        synthesis = self.synthesize_educational_memory(
            user_profile=user_profile,
            mistake_history=mistake_history,
            vocab_mastery=vocab_mastery,
            test_results=test_results,
            practice_attempts=practice_attempts
        )
        return synthesis.model_dump()
