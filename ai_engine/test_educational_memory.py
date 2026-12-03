import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_service import EducationalMemorySynthesis
from app import app


class EducationalMemoryTests(unittest.TestCase):
    def test_local_agent_accepts_legacy_learning_records(self):
        # Agent selection happens at import. Use a fresh process to exercise the missing-SDK branch.
        result = subprocess.run(
            [sys.executable, "-c", """
import json
import sys
sys.modules['google.antigravity'] = None
from fastapi.testclient import TestClient
from app import app
with TestClient(app) as client:
    response = client.post('/api/v1/ai/synthesize-memory', json=json.load(sys.stdin))
    response.raise_for_status()
    print(response.text)
"""],
            cwd=Path(__file__).parent,
            input=json.dumps({
                "user_profile": {"target_overall_band": 8.0},
                "mistake_history": [
                    {"topic_category": "Conditionals", "occurrence_count": 3},
                    {"category": "Articles", "is_resolved": True},
                ],
                "vocab_mastery": [
                    {"word_details": {"word": "alleviate"}, "times_reviewed": 4, "times_correct": 3},
                ],
                "test_results": [
                    {"skill": "full_mock", "sub_scores": {"writing": 7.5, "listening": 8.0}},
                    {"skill": "writing", "overall_band": 7.0},
                ],
            }),
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        memory = json.loads(result.stdout)
        self.assertEqual(memory["skill_mastery_vector"]["writing"], 7.0)
        self.assertEqual(memory["skill_mastery_vector"]["listening"], 8.0)
        self.assertEqual(memory["retention_rate"], 0.75)
        self.assertEqual(memory["weak_grammar_topics"], ["Conditionals"])
        self.assertEqual(memory["critical_weaknesses"][0]["severity"], "high")
        self.assertEqual(memory["scheduled_reviews"], [{"word": "alleviate", "mastery_level": 0, "interval_days": 1}])
        self.assertEqual(memory["remediation_plan"]["target_band_gap"], 1.0)

    def test_memory_and_coach_routes_forward_records_to_the_agent(self):
        with patch("ai_service.GoogleAntigravityAgent") as agent, TestClient(app) as client:
            synthesize = agent.return_value.synthesize_educational_memory
            synthesize.return_value = EducationalMemorySynthesis(ai_coach_notes="Practice conditionals")
            payload = {
                "user_profile": {"target_overall_band": 7.5},
                "mistake_history": [],
                "vocab_mastery": None,
                "test_results": [],
                "practice_attempts": [{"skill": "grammar"}],
            }

            memory = client.post("/v1/ai/synthesize-memory", json=payload)
            plan = client.post("/api/v1/ai/generate-ai-coach-plan", json=payload)

        self.assertEqual((memory.status_code, plan.status_code), (200, 200))
        self.assertEqual(plan.json(), memory.json())
        self.assertEqual(plan.json()["ai_coach_notes"], "Practice conditionals")
        self.assertEqual(agent.call_count, 2)
        agent.assert_called_with(agent_id="antigravity-educational-memory-agent", model="gemini-1.5-pro")
        self.assertEqual(synthesize.call_count, 2)
        synthesize.assert_called_with(**payload)
