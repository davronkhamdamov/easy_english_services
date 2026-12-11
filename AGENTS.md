# AI Engine navigation guide

Start with the navigation guide, then read the current implementation and tests relevant to the task. Follow callers and dependencies as needed. Verify the current code even if you worked on it before, and update the guide when a change moves an entry point or changes where future work should start.

All file paths below start in `ai_engine/`. Run `python -m uvicorn app:app` and `python -m unittest discover -v` from that directory with `requirements.txt` installed. `app.py` owns HTTP validation, legacy request keys and route aliases. `ai_service.py` exposes `AIService` and the response types for existing Python callers, including Django’s local memory fallback.

| Task | Start here | Regression tests |
| --- | --- | --- |
| Change writing prompts or evaluation fallback | `writing.py` → `evaluate_writing`, `evaluate_writing_zai`. HTTP starts at `app.py` → `evaluate_writing` or `zai_evaluate_writing`. | `test_text_features.py` |
| Change vocabulary explanations | `vocabulary.py` → `explain_vocabulary`, `explain_vocabulary_zai`. HTTP starts at `app.py` → `explain_vocabulary` or `zai_explain_vocabulary`. | `test_text_features.py` |
| Change sentence-builder feedback | `sentence_builder.py` → `evaluate_sentence_builder`, `evaluate_sentence_builder_zai`. HTTP starts at `app.py` → `evaluate_sentence_builder` or `zai_evaluate_sentence_builder`. | `test_text_features.py` |
| Change audio transcription or speaking feedback | `speaking.py` → `WhisperTranscriber.transcribe` or `evaluate_speaking`. `app.py` → `transcribe_speaking` and `evaluate_speaking` own temporary uploads and HTTP errors. | `test_speaking.py` |
| Change memory synthesis or coach plans | `educational_memory.py` → `GoogleAntigravityAgent.synthesize_educational_memory`. HTTP starts at `app.py` → `synthesize_memory` or `generate_ai_coach_plan`. | `test_educational_memory.py` |
| Change Z.AI chat, web search, or shared JSON parsing | `zai_provider.py` → `chat_zai`, `get_zai_client`, or `parse_json_from_response`. HTTP chat starts at `app.py` → `zai_chat`. | `test_text_features.py` |

- Writing tries OpenAI first unless the request selects Z.AI and returns HTTP 503 if neither provider can evaluate the essay. Vocabulary uses Z.AI whenever configured or requested. Sentence Builder screens out single-word answers locally, then tries Z.AI and OpenAI in that order. Requests explicitly for Z.AI use only that provider. Full sentence evaluation returns HTTP 503 if no provider can grade the answer.
- Requests to a configured engine require its service key outside the health endpoint. Speaking uploads accept up to 10 MiB and 3 minutes of audio. The FastAPI worker shares one `AIService` and one lazily loaded local Whisper model across requests. `speaking.py` patches `av.open` at import and checks the patch again before local decoding.
- Memory synthesis selects the local agent only when importing the Antigravity SDK fails. Its local agent accepts legacy `topic_category` and `word_details.word` fields. Speaking feedback has its own local fallback for SDK or cloud errors.
