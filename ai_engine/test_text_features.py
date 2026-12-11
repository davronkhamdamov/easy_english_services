import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app
from ai_service import AIService


def completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class TextFeatureTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, OPENAI_API_KEY="", GEMINI_API_KEY="", ZAI_API_KEY=""):
            self.engine = AIService()
        self.enterContext(patch.object(app, "ai_engine", self.engine))
        self.openai = MagicMock()
        self.zai = MagicMock()
        self.enterContext(patch.dict(sys.modules, openai=self.openai, zai=self.zai))
        self.client = self.enterContext(TestClient(app.app))
        openai_client = self.openai.OpenAI.return_value
        openai_client.__enter__.return_value = openai_client
        self.openai_completion = openai_client.chat.completions.create
        self.zai_completion = self.zai.ZaiClient.return_value.chat.completions.create

    def test_writing_routes_accept_legacy_keys_and_preserve_precedence(self):
        self.engine.openai_api_key = "test-openai"
        self.openai_completion.return_value = completion('{"strengths": ["Essay feedback"]}')
        with patch.object(self.engine, "evaluate_writing", wraps=self.engine.evaluate_writing) as evaluate:
            for path, key in (
                ("/v1/ai/evaluate-writing", "essay_text"),
                ("/api/v1/ai/evaluate-writing", "essay"),
                ("/api/v1/writing/evaluate", "text"),
                ("/api/v1/writing/evaluate/", "essay"),
            ):
                with self.subTest(path=path):
                    response = self.client.post(path, json={key: "  An essay.  "})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        set(response.json()),
                        {"strengths", "weaknesses", "grammar_corrections", "improved_sample"},
                    )
                    evaluate.assert_called_with("An essay.", "Task 2", "", provider=None)

        response = self.client.post(path, json={"essay_text": " ", "essay": "Ignored"})
        self.assertEqual((response.status_code, response.json()), (400, {"detail": "Essay text cannot be empty."}))

    def test_writing_uses_openai_then_zai_then_returns_unavailable(self):
        self.engine.openai_api_key = "test-openai"
        self.engine.zai_api_key = "test-zai"
        self.openai_completion.return_value = completion('{"strengths": ["OpenAI feedback"]}')
        self.zai_completion.return_value = completion('```json\n{"strengths": ["Z.AI feedback"]}\n```')
        url = "/api/v1/ai/evaluate-writing"
        payload = {"essay": "An essay.", "task_type": "Task 1", "prompt": "Describe the diagram."}

        response = self.client.post(url, json=payload)
        self.assertEqual(response.json()["strengths"], ["OpenAI feedback"])
        self.assertEqual(self.openai_completion.call_args.kwargs["model"], "gpt-4o")
        self.assertEqual(
            self.openai_completion.call_args.kwargs["messages"][1]["content"],
            "Task Type: Task 1\nPrompt: Describe the diagram.\nStudent Essay:\nAn essay.",
        )
        self.zai_completion.assert_not_called()

        self.openai_completion.reset_mock()
        response = self.client.post(url, json={**payload, "provider": "GLM"})
        self.assertEqual(response.json()["strengths"], ["Z.AI feedback"])
        self.openai_completion.assert_not_called()

        response = self.client.post("/v1/ai/zai/evaluate-writing", json=payload)
        self.assertEqual(response.json()["strengths"], ["Z.AI feedback"])
        self.openai_completion.assert_not_called()

        self.openai_completion.side_effect = RuntimeError("Provider offline")
        response = self.client.post(url, json=payload)
        self.assertEqual(response.json()["strengths"], ["Z.AI feedback"])

        self.zai_completion.return_value = completion("invalid JSON")
        response = self.client.post(url, json=payload)
        self.assertEqual(response.status_code, 503)
        self.engine.openai_api_key = self.engine.zai_api_key = ""
        self.assertEqual(self.client.post(url, json=payload).status_code, 503)

    def test_vocabulary_preserves_word_when_zai_omits_it_and_falls_back_on_bad_data(self):
        self.engine.zai_api_key = "test-zai"
        self.zai_completion.return_value = completion(
            'Explanation: {"definition": "To ease", "cefr_level": "B2", '
            '"collocations": [], "idioms": [], "phrasal_verbs": [], "examples": []}'
        )
        response = self.client.post("/api/v1/ai/explain-vocabulary", json={"word": "alleviate", "provider": "openai"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["word"], "alleviate")
        self.assertEqual(response.json()["definition"], "To ease")

        self.zai_completion.return_value = completion('{"definition": "Incomplete response"}')
        response = self.client.post("/api/v1/ai/zai/explain-vocabulary", json={"word": "alleviate"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["cefr_level"], "C1")
        self.assertIn("alleviate growth", response.json()["collocations"])

    def test_sentence_builder_routes_accept_legacy_keys(self):
        self.engine.zai_api_key = "test-zai"
        self.zai_completion.return_value = completion(
            '{"is_correct": true, "feedback": "Alleviate is used naturally.", "corrections": [], '
            '"band_8_expressions": ["The treatment was introduced to alleviate chronic pain."]}'
        )
        for path, payload in (
            ("/v1/ai/evaluate-sentence-builder", {"target_word": "alleviate", "user_sentence": "We alleviate pain."}),
            ("/api/v1/ai/evaluate-sentence-builder", {"target": "alleviate", "sentence": "We ALLEVIATE pain."}),
            ("/api/v1/grammar/evaluate", {"word": "alleviate", "user_input": "We alleviate pain."}),
            ("/api/v1/grammar/evaluate/", {"word": "alleviate", "text": "We alleviate pain."}),
        ):
            with self.subTest(path=path):
                response = self.client.post(path, json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["is_correct"])
                self.assertEqual(response.json()["feedback"], "Alleviate is used naturally.")
        self.assertEqual(self.zai_completion.call_count, 4)

        url = "/api/v1/ai/zai/evaluate-sentence-builder"
        response = self.client.post(url, json={"sentence": " "})
        self.assertEqual((response.status_code, response.json()), (400, {"detail": "Sentence text cannot be empty."}))

    def test_sentence_builder_rejects_fragments_without_a_provider(self):
        url = "/api/v1/ai/evaluate-sentence-builder"
        for sentence in ("fuh", "Foster!", "?!"):
            with self.subTest(sentence=sentence):
                response = self.client.post(url, json={"target_word": "Foster", "user_sentence": sentence})
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["is_correct"])
                self.assertIn("complete academic sentence", response.json()["feedback"])
                self.assertIn("Foster", response.json()["feedback"])
                self.assertEqual(response.json()["corrections"], [])
        self.zai_completion.assert_not_called()
        self.openai_completion.assert_not_called()

        response = self.client.post(url, json={"target_word": "Foster", "user_sentence": "Foster gibberish here."})
        self.assertEqual(response.status_code, 503)

    def test_sentence_builder_passes_prompt_and_returns_specific_feedback(self):
        self.engine.zai_api_key = "test-zai"
        result = {
            "is_correct": False,
            "feedback": "The sentence needs a subordinate clause or passive voice.",
            "corrections": ["Add a clause beginning with 'although'."],
            "band_8_expressions": ["Although initial costs are high, the policy fosters long-term growth."],
        }
        self.zai_completion.return_value = completion(json.dumps(result))
        response = self.client.post("/api/v1/ai/evaluate-sentence-builder", json={
            "target_word": "Foster",
            "user_sentence": "The policy fosters growth.",
            "prompt": "Include a subordinate clause or use passive voice.",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        messages = self.zai_completion.call_args.kwargs["messages"]
        self.assertEqual(json.loads(messages[1]["content"]), {
            "target_word": "Foster",
            "student_sentence": "The policy fosters growth.",
            "exercise_instructions": "Include a subordinate clause or use passive voice.",
        })

    def test_sentence_builder_uses_openai_when_zai_fails(self):
        self.engine.zai_api_key = "test-zai"
        self.engine.openai_api_key = "test-openai"
        self.zai_completion.return_value = completion('{"is_correct": "true", "feedback": "Invalid verdict"}')
        payload = {"target_word": "Foster", "user_sentence": "Growth was fostered by the new policy."}
        self.openai_completion.return_value = completion('{"is_correct": true, "feedback": "Natural use of passive voice."}')

        response = self.client.post("/api/v1/ai/evaluate-sentence-builder", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["feedback"], "Natural use of passive voice.")
        self.openai_completion.assert_called_once()

        response = self.client.post("/api/v1/ai/zai/evaluate-sentence-builder", json=payload)
        self.assertEqual(response.status_code, 503)
        self.openai_completion.assert_called_once()

    def test_free_sentence_accepts_short_informal_writing(self):
        self.engine.zai_api_key = "test-zai"
        self.zai_completion.return_value = completion(
            '{"is_correct": true, "feedback": "A grammatical imperative."}'
        )
        response = self.client.post("/api/v1/ai/evaluate-sentence-builder", json={
            "user_sentence": "Go!",
            "free_writing": True,
        })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["is_correct"])
        self.assertIn(
            "Accept informal English",
            self.zai_completion.call_args.kwargs["messages"][0]["content"],
        )

    def test_zai_chat_web_search_and_errors(self):
        messages = [{"role": "user", "content": "IELTS writing examples"}]
        url = "/api/v1/ai/zai/chat"
        response = self.client.post(url, json={"messages": messages})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "ZAI_API_KEY is not set or ZaiClient failed to load.")

        self.engine.zai_api_key = "test-zai"
        self.zai_completion.return_value = completion("Here are two examples.")
        response = self.client.post(url, json={"messages": messages, "use_web_search": True})
        self.assertEqual(response.json(), {
            "response": "Here are two examples.", "model": "glm-5.3-flash", "provider": "z.ai",
        })
        self.assertEqual(self.zai_completion.call_args.kwargs["tools"], [{
            "type": "web_search", "web_search": {"search_query": "IELTS writing examples", "search_result": True},
        }])

        self.zai_completion.side_effect = RuntimeError("Provider offline")
        response = self.client.post(url, json={"messages": messages})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Z.AI chat error: Provider offline")
