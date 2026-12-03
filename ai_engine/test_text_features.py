import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        self.openai = Mock()
        self.zai = Mock()
        self.enterContext(patch.dict(sys.modules, openai=self.openai, zai=self.zai))
        self.client = self.enterContext(TestClient(app.app))
        self.openai_completion = self.openai.OpenAI.return_value.chat.completions.create
        self.zai_completion = self.zai.ZaiClient.return_value.chat.completions.create

    def test_writing_routes_accept_legacy_keys_and_preserve_precedence(self):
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

    def test_writing_uses_openai_then_zai_then_mock(self):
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
        self.assertIn("Well-developed body paragraphs", response.json()["strengths"][0])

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
        self.zai_completion.side_effect = RuntimeError("Provider offline")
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
        self.assertEqual(self.zai_completion.call_count, 4)

        url = "/api/v1/ai/zai/evaluate-sentence-builder"
        response = self.client.post(url, json={"target": "alleviate", "sentence": "We help."})
        self.assertFalse(response.json()["is_correct"])
        response = self.client.post(url, json={"sentence": " "})
        self.assertEqual((response.status_code, response.json()), (400, {"detail": "Sentence text cannot be empty."}))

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
