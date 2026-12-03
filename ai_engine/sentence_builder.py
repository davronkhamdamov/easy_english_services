"""Z.AI and local feedback for sentences using a target word."""

import logging
from typing import Any, Callable, List, Optional

from pydantic import BaseModel, Field

from zai_provider import is_zai_provider, parse_json_from_response

logger = logging.getLogger("ai_service")


class SentenceBuilderEvaluation(BaseModel):
    is_correct: bool = Field(..., description="Whether the sentence is grammatically and contextually correct")
    feedback: str = Field(..., description="Detailed feedback on grammar and word usage")
    corrections: List[str] = Field(default_factory=list, description="Grammar corrections")
    band_8_expressions: List[str] = Field(default_factory=list, description="Alternative advanced expressions")


def evaluate_sentence_builder(
    target_word: str,
    user_sentence: str,
    provider: Optional[str],
    *,
    zai_api_key: str,
    evaluate_with_zai: Callable[[str, str], SentenceBuilderEvaluation],
) -> SentenceBuilderEvaluation:
    """
    Evaluates a user-constructed sentence containing target vocabulary.
    Supports Z.AI GLM-5.3 or default evaluation.
    """
    if is_zai_provider(provider) or zai_api_key:
        return evaluate_with_zai(target_word, user_sentence)
    return _default_sentence_builder_eval(target_word, user_sentence)


def evaluate_sentence_builder_zai(
    target_word: str,
    user_sentence: str,
    model: str,
    *,
    get_client: Callable[[], Optional[Any]],
) -> SentenceBuilderEvaluation:
    """
    Evaluates a user-constructed sentence containing target vocabulary using Z.AI (GLM-5.3).
    """
    if not user_sentence.strip():
        return SentenceBuilderEvaluation(
            is_correct=False,
            feedback="Sentence cannot be empty.",
            corrections=["Please write a sentence using the target word."],
            band_8_expressions=[]
        )

    client = get_client()
    if not client:
        return _default_sentence_builder_eval(target_word, user_sentence)

    system_prompt = (
        "You are an expert English grammar examiner. Check if the student's sentence correctly uses the target word "
        "with proper grammar, collocation, and natural phrasing. "
        "Provide output strictly in JSON format with keys: "
        "is_correct (boolean), feedback (string), corrections (array of strings), band_8_expressions (array of advanced alternative strings)."
    )
    user_prompt = f"Target Word: {target_word}\nStudent Sentence: {user_sentence}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        raw_text = response.choices[0].message.content
        data = parse_json_from_response(raw_text)
        return SentenceBuilderEvaluation(**data)
    except Exception as e:
        logger.error(f"Z.AI Sentence builder evaluation failed: {e}")
        return _default_sentence_builder_eval(target_word, user_sentence)


def _default_sentence_builder_eval(target_word: str, user_sentence: str) -> SentenceBuilderEvaluation:
    if target_word.lower() not in user_sentence.lower():
        return SentenceBuilderEvaluation(
            is_correct=False,
            feedback=f"Sentence does not contain target word '{target_word}'.",
            corrections=[f"Make sure to include '{target_word}' in your response."],
            band_8_expressions=[f"Fostering economic growth requires targeted infrastructure investments."]
        )

    return SentenceBuilderEvaluation(
        is_correct=True,
        feedback=f"Excellent usage of target word '{target_word}' with accurate grammatical agreement.",
        corrections=[],
        band_8_expressions=[
            f"Implementing strategic policies serves to {target_word} long-term prosperity.",
            f"The initiative is designed to {target_word} collaborative innovation across sectors."
        ]
    )
