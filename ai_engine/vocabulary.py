"""Contextual vocabulary explanations from Z.AI or the local fallback."""

import logging
from typing import Any, Callable, List, Optional

from pydantic import BaseModel

from zai_provider import is_zai_provider, parse_json_from_response

logger = logging.getLogger("ai_service")


class VocabularyExplanation(BaseModel):
    word: str
    definition: str
    cefr_level: str
    collocations: List[str]
    idioms: List[str]
    phrasal_verbs: List[str]
    examples: List[str]


def explain_vocabulary(
    word: str,
    context_sentence: str,
    provider: Optional[str],
    *,
    zai_api_key: str,
    explain_with_zai: Callable[[str, str], VocabularyExplanation],
) -> VocabularyExplanation:
    """Use Z.AI when requested or configured and otherwise return a local explanation."""
    if is_zai_provider(provider) or zai_api_key:
        return explain_with_zai(word, context_sentence)

    return _mock_vocabulary_explanation(word)


def explain_vocabulary_zai(
    word: str,
    context_sentence: str,
    model: str,
    *,
    get_client: Callable[[], Optional[Any]],
) -> VocabularyExplanation:
    """
    Explains vocabulary in context using Z.AI (GLM-5.3).
    """
    client = get_client()
    if not client:
        return _mock_vocabulary_explanation(word)

    system_prompt = (
        "You are an expert English linguist and IELTS lexicographer. Explain the given vocabulary word in context. "
        "Provide response strictly in valid JSON format with keys: "
        "word (string), definition (string), cefr_level (string, e.g. B2, C1, C2), "
        "collocations (array of strings), idioms (array of strings), phrasal_verbs (array of strings), "
        "examples (array of strings)."
    )
    user_prompt = f"Word: {word}\nContext: {context_sentence}"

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
        if "word" not in data:
            data["word"] = word
        return VocabularyExplanation(**data)
    except Exception as e:
        logger.error(f"Z.AI Vocabulary explanation failed: {e}")
        return _mock_vocabulary_explanation(word)


def _mock_vocabulary_explanation(word: str) -> VocabularyExplanation:
    return VocabularyExplanation(
        word=word,
        definition=f"The academic definition and contextual significance of '{word}'.",
        cefr_level="C1",
        collocations=[f"{word} growth", f"foster {word}", f"vital {word}"],
        idioms=[f"in terms of {word}"],
        phrasal_verbs=["bring about", "carry out"],
        examples=[
            f"The implementation of policies aims to elevate {word} standards.",
            f"Modern education frameworks emphasize the role of {word}."
        ]
    )
