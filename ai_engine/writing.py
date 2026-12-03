"""IELTS writing prompts, provider selection, and qualitative feedback."""

import json
import logging
from typing import Any, Callable, List, Optional

from pydantic import BaseModel, Field

from zai_provider import is_zai_provider, parse_json_from_response

logger = logging.getLogger("ai_service")


class WritingEvaluation(BaseModel):
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    grammar_corrections: List[str] = Field(default_factory=list)
    improved_sample: str = Field(default="")


def evaluate_writing(
    essay_text: str,
    task_type: str,
    prompt: str,
    provider: Optional[str],
    *,
    openai_api_key: str,
    zai_api_key: str,
    evaluate_with_zai: Callable[[str, str, str], WritingEvaluation],
) -> WritingEvaluation:
    """
    Evaluates IELTS Writing Task 1 or Task 2 essay.
    Supports OpenAI GPT-4o, Z.AI GLM-5.3, or automatic fallback.
    """
    if not essay_text.strip():
        raise ValueError("Essay text cannot be empty.")

    if is_zai_provider(provider):
        return evaluate_with_zai(essay_text, task_type, prompt)

    # Primary: OpenAI GPT-4o
    if openai_api_key:
        try:
            import openai
            client = openai.OpenAI(api_key=openai_api_key)

            system_prompt = (
                "You are an expert official IELTS Writing examiner. Evaluate the student's essay based on "
                "the 4 official criteria: Task Achievement/Response, Coherence & Cohesion, Lexical Resource, "
                "and Grammatical Range & Accuracy. Do NOT include any numerical band scores. Provide qualitative JSON feedback."
            )

            user_prompt = f"Task Type: {task_type}\nPrompt: {prompt}\nStudent Essay:\n{essay_text}"

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
            )

            data = json.loads(response.choices[0].message.content)
            return WritingEvaluation(**data)

        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}. Attempting Z.AI fallback if available...")

    # Fallback to Z.AI
    if zai_api_key:
        return evaluate_with_zai(essay_text, task_type, prompt)

    # Final fallback mock
    logger.warning("No AI API keys configured. Returning fallback mock evaluation.")
    return _mock_writing_evaluation()


def evaluate_writing_zai(
    essay_text: str,
    task_type: str,
    prompt: str,
    model: str,
    *,
    get_client: Callable[[], Optional[Any]],
) -> WritingEvaluation:
    """
    Evaluates IELTS Writing Task 1 or Task 2 essay using Z.AI (GLM-5.3).
    """
    client = get_client()
    if not client:
        logger.warning("ZAI_API_KEY not configured. Falling back to mock writing evaluation.")
        return _mock_writing_evaluation()

    system_prompt = (
        "You are an expert official IELTS Writing examiner. Evaluate the student's essay based on "
        "the 4 official criteria: Task Achievement/Response, Coherence & Cohesion, Lexical Resource, "
        "and Grammatical Range & Accuracy. Do NOT include any numerical band scores. "
        "Output strictly valid JSON with keys: strengths (array of strings), "
        "weaknesses (array of strings), grammar_corrections (array of strings), improved_sample (string)."
    )
    user_prompt = f"Task Type: {task_type}\nPrompt: {prompt}\nStudent Essay:\n{essay_text}"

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
        return WritingEvaluation(**data)
    except Exception as e:
        logger.error(f"Z.AI Writing evaluation failed: {e}")
        return _mock_writing_evaluation()


def _mock_writing_evaluation() -> WritingEvaluation:
    return WritingEvaluation(
        strengths=[
            "Well-developed body paragraphs with clear topic sentences.",
            "Effective use of academic connectors (e.g. Furthermore, Consequently)."
        ],
        weaknesses=[
            "Minor repetition of vocabulary in paragraph 3.",
            "Slight punctuation inaccuracy in sentence 2."
        ],
        grammar_corrections=[
            "Original: 'It have many benefits'... Correction: 'It has many benefits'"
        ],
        improved_sample="While higher education represents a significant financial investment, providing universal tuition-free access fosters economic mobility..."
    )
