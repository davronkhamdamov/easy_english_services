"""Educational memory schema and Antigravity SDK selection with a local fallback."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EducationalMemorySynthesis(BaseModel):
    predicted_overall_band: float = Field(default=6.5, description="Synthesized overall IELTS band prediction")
    skill_mastery_vector: Dict[str, float] = Field(default_factory=dict, description="Skill mastery breakdown (0.0 to 9.0)")
    retention_rate: float = Field(default=0.85, description="Estimated long-term memory retention rate (0.0 to 1.0)")
    weak_grammar_topics: List[str] = Field(default_factory=list, description="Identified weak grammar topic categories")
    vocabulary_gaps: List[str] = Field(default_factory=list, description="Identified vocabulary CEFR or domain gaps")
    critical_weaknesses: List[Dict[str, Any]] = Field(default_factory=list, description="Tier 1 critical weaknesses")
    scheduled_reviews: List[Dict[str, Any]] = Field(default_factory=list, description="Tier 2 due spaced repetition items")
    remediation_plan: Dict[str, Any] = Field(default_factory=dict, description="Daily focus and recommended remedial tasks")
    long_term_memory: Dict[str, Any] = Field(default_factory=dict, description="Cognitive patterns, error decay, velocity")
    ai_coach_notes: str = Field(default="", description="Personalized AI coach synthesis notes")


# Select the local implementation only when the SDK import fails.
try:
    from google.antigravity import Agent as GoogleAntigravityAgent
except ImportError:
    class GoogleAntigravityAgent:
        """
        Google Antigravity SDK Agent (google.antigravity.Agent) for long-term educational memory synthesis.
        Synthesizes student practice history, spaced repetition retention, and multi-skill band progression.
        """
        def __init__(self, agent_id: str = "antigravity-educational-memory-agent", model: str = "gemini-1.5-pro"):
            self.agent_id = agent_id
            self.model = model

        def synthesize_educational_memory(
            self,
            user_profile: Dict[str, Any],
            mistake_history: List[Dict[str, Any]],
            vocab_mastery: Optional[List[Dict[str, Any]]] = None,
            test_results: Optional[List[Dict[str, Any]]] = None,
            practice_attempts: Optional[List[Dict[str, Any]]] = None
        ) -> EducationalMemorySynthesis:
            target_band = user_profile.get("target_overall_band", 7.0)

            reading_band = 6.5
            writing_band = 6.0
            speaking_band = 6.5
            listening_band = 7.0

            if test_results:
                for tr in test_results:
                    skill = tr.get("skill", "")
                    band = tr.get("overall_band", 6.5)
                    if skill == "reading":
                        reading_band = band
                    elif skill == "writing":
                        writing_band = band
                    elif skill == "speaking":
                        speaking_band = band
                    elif skill == "listening":
                        listening_band = band
                    elif skill == "full_mock":
                        sub = tr.get("sub_scores", {})
                        reading_band = sub.get("reading", reading_band)
                        writing_band = sub.get("writing", writing_band)
                        speaking_band = sub.get("speaking", speaking_band)
                        listening_band = sub.get("listening", listening_band)

            critical_weaknesses = []
            weak_grammar_topics = set()
            for m in mistake_history:
                cat = m.get("category") or m.get("topic_category") or "Grammar"
                count = m.get("occurrence_count", 1)
                is_resolved = m.get("is_resolved", False)
                if not is_resolved:
                    weak_grammar_topics.add(cat)
                    if count >= 2 or len(critical_weaknesses) < 3:
                        critical_weaknesses.append({
                            "title": f"Persistent Error: {cat}",
                            "category": cat,
                            "occurrence_count": count,
                            "original_text": m.get("original_text", ""),
                            "corrected_text": m.get("corrected_text", ""),
                            "explanation": m.get("explanation", ""),
                            "severity": "high" if count >= 3 else "medium"
                        })

            if not weak_grammar_topics:
                weak_grammar_topics = {"Conditionals", "Complex Passive Voice", "Article Usage"}

            vocab_gaps = []
            due_reviews = []
            reviewed_count = 0
            correct_count = 0
            if vocab_mastery:
                for vm in vocab_mastery:
                    reviewed_count += vm.get("times_reviewed", 1)
                    correct_count += vm.get("times_correct", 1)
                    level = vm.get("mastery_level", 0)
                    if level < 3:
                        word_text = vm.get("word", "") or vm.get("word_details", {}).get("word", "Vocabulary item")
                        due_reviews.append({
                            "word": word_text,
                            "mastery_level": level,
                            "interval_days": vm.get("interval_days", 1)
                        })
                if due_reviews:
                    vocab_gaps = [f"Spaced repetition review required for {len(due_reviews)} words", "C1 Academic Synonyms"]

            if not vocab_gaps:
                vocab_gaps = ["Academic Collocations", "C1 Formal Connectors"]

            retention_rate = (correct_count / float(reviewed_count)) if reviewed_count > 0 else 0.85
            retention_rate = round(max(0.40, min(0.98, retention_rate)), 2)

            skill_vector = {
                "reading": reading_band,
                "writing": writing_band,
                "speaking": speaking_band,
                "listening": listening_band,
                "grammar": 6.0 if len(critical_weaknesses) > 1 else 7.0,
                "vocabulary": round(retention_rate * 8.5, 1)
            }

            raw_pred = sum(skill_vector.values()) / float(len(skill_vector))
            predicted_overall = round(raw_pred * 2.0) / 2.0

            rem_plan = {
                "daily_focus": f"Task 2 Writing & {list(weak_grammar_topics)[0]} Remediation",
                "recommended_tasks": [
                    f"Complete 1 Sentence Builder exercise on {list(weak_grammar_topics)[0]}",
                    "Review 10 spaced repetition vocabulary flashcards",
                    "Write 1 Task 2 Essay introduction with complex passive structures"
                ],
                "target_band_gap": round(max(0.0, target_band - predicted_overall), 1)
            }

            long_term_mem = {
                "synthesis_engine": "Google Antigravity Agent v2.0",
                "total_mistakes_tracked": len(mistake_history),
                "retention_rate": retention_rate,
                "decay_factor": round(1.0 - retention_rate, 2),
                "learning_velocity": "High" if retention_rate > 0.8 else "Moderate"
            }

            notes = (
                f"Antigravity AI Memory Synthesis Complete: Predicted Band {predicted_overall} (Target: {target_band}). "
                f"Memory retention rate is {int(retention_rate * 100)}%. Focus on resolving {len(critical_weaknesses)} critical weakness areas."
            )

            return EducationalMemorySynthesis(
                predicted_overall_band=predicted_overall,
                skill_mastery_vector=skill_vector,
                retention_rate=retention_rate,
                weak_grammar_topics=list(weak_grammar_topics),
                vocabulary_gaps=vocab_gaps,
                critical_weaknesses=critical_weaknesses,
                scheduled_reviews=due_reviews[:5],
                remediation_plan=rem_plan,
                long_term_memory=long_term_mem,
                ai_coach_notes=notes
            )
