import io
import os
import wave
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import app
from ai_service import AIService


def wav_recording(seconds=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(1)
        audio.setframerate(8000)
        audio.writeframes(bytes(8000 * seconds))
    return stream.getvalue()


class SpeakingTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, OPENAI_API_KEY="", GEMINI_API_KEY="", ZAI_API_KEY=""):
            self.engine = AIService()
        self.enterContext(patch.object(app, "ai_engine", self.engine))
        self.openai = Mock()
        self.whisper = Mock()
        self.enterContext(patch.dict(sys.modules, openai=self.openai, faster_whisper=self.whisper))
        self.client = self.enterContext(TestClient(app.app))
        self.cloud_transcribe = self.openai.OpenAI.return_value.audio.transcriptions.create
        self.local_transcribe = self.whisper.WhisperModel.return_value.transcribe

    def test_cloud_transcription_receives_upload_and_removes_it(self):
        self.engine.openai_api_key = "test-openai"

        recording = wav_recording()

        def transcribe(*, model, file):
            self.assertEqual(model, "whisper-1")
            self.assertEqual(file.read(), recording)
            return SimpleNamespace(text="Cloud transcription")

        self.cloud_transcribe.side_effect = transcribe
        response = self.client.post("/v1/ai/transcribe-speaking", files={"file": ("sample.wav", recording)})
        self.assertEqual((response.status_code, response.json()), (200, {"transcript": "Cloud transcription"}))
        audio_file = self.cloud_transcribe.call_args.kwargs["file"]
        self.assertTrue(audio_file.closed)
        self.assertEqual(Path(audio_file.name).suffix, ".wav")
        self.assertFalse(Path(audio_file.name).exists())
        self.whisper.WhisperModel.assert_not_called()

    def test_local_whisper_reuses_model_across_routes_and_patches_pyav(self):
        self.engine.openai_api_key = "test-openai"
        self.cloud_transcribe.side_effect = RuntimeError("Cloud unavailable")
        audio_paths = []
        av = SimpleNamespace()

        def open_audio(path, **kwargs):
            if "metadata_errors" in kwargs:
                raise TypeError("unexpected keyword argument 'metadata_errors'")
            self.assertEqual(Path(path).read_bytes(), b"uploaded bytes")

        av.open = Mock(side_effect=open_audio)
        original_open = av.open

        def transcribe(path, *, beam_size):
            audio_paths.append(Path(path))
            self.assertEqual(beam_size, 5)
            av.open(path, metadata_errors="ignore")
            return iter([SimpleNamespace(text=" I buyed"), SimpleNamespace(text="books.")]), None

        self.local_transcribe.side_effect = transcribe
        with patch.dict(sys.modules, {"av": av, "google.antigravity": None}), patch.object(app, "validate_audio"):
            response = self.client.post("/api/v1/ai/transcribe-speaking", files={"file": ("sample", b"uploaded bytes")})
            self.assertEqual((response.status_code, response.json()), (200, {"transcript": "I buyed books."}))
            patched_open = av.open
            response = self.client.post(
                "/api/v1/ai/evaluate-speaking",
                files={"file": ("sample.wav", b"uploaded bytes")},
                data={"part": "2", "prompt": "Talk about books"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transcript"], "I buyed books.")
        self.assertIn("irregular past tense", response.json()["grammar_errors"][0])
        self.assertIn("Talk about books", response.json()["vocabulary_tips"][0])
        self.whisper.WhisperModel.assert_called_once_with("tiny", device="cpu", compute_type="int8")
        self.assertIs(av.open, patched_open)
        self.assertEqual(original_open.call_count, 4)
        self.assertEqual(len(audio_paths), 2)
        self.assertTrue(all(path.suffix == ".wav" and not path.exists() for path in audio_paths))

    def test_speaking_prefers_transcript_and_preserves_error_mapping(self):
        url = "/v1/ai/evaluate-speaking"
        with patch.dict(sys.modules, {"google.antigravity": None}):
            response = self.client.post(url, data={"transcript": "  I read books.  "}, files={"file": ("sample.wav", wav_recording())})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transcript"], "I read books.")
        self.whisper.WhisperModel.assert_not_called()

        response = self.client.post(url)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Neither audio_filepath nor transcript_text was provided for speaking evaluation.")

        self.local_transcribe.side_effect = ValueError("Invalid audio")
        response = self.client.post(url, files={"file": ("sample.wav", wav_recording())})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Speaking evaluation is temporarily unavailable.")
        audio_path = self.local_transcribe.call_args.args[0]
        self.assertFalse(Path(audio_path).exists())

    def test_cloud_speaking_combines_stream_and_keeps_input_transcript(self):
        self.engine.gemini_api_key = "test-gemini"
        agy = Mock()

        async def response_tokens():
            yield '{"strengths": ['
            yield '"Clear response"]}'

        cloud_agent = AsyncMock()
        cloud_agent.__aenter__.return_value.chat.return_value = response_tokens()
        agy.Agent.return_value = cloud_agent
        google = SimpleNamespace(antigravity=agy)
        with patch.dict(sys.modules, {"google": google, "google.antigravity": agy}):
            response = self.client.post("/api/v1/ai/evaluate-speaking", data={"part": 3, "transcript": "My transcript"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transcript"], "My transcript")
        self.assertEqual(response.json()["strengths"], ["Clear response"])
        cloud_agent.__aenter__.return_value.chat.assert_awaited_once_with("Part: 3\nPrompt: \nStudent Transcript:\nMy transcript")


    def test_rejects_bad_oversized_and_overlong_audio_before_transcription(self):
        route = "/api/v1/ai/transcribe-speaking"
        self.assertEqual(self.client.post(route, files={"file": ("bad.wav", b"invalid")}).status_code, 400)
        self.assertEqual(self.client.post(route, files={"file": ("long.wav", wav_recording(181))}).status_code, 413)
        with patch.object(app, "MAX_AUDIO_BYTES", 100):
            self.assertEqual(self.client.post(route, files={"file": ("big.wav", wav_recording())}).status_code, 413)
        self.openai.OpenAI.assert_not_called()
        self.whisper.WhisperModel.assert_not_called()

    def test_service_key_and_json_transcript(self):
        route = "/api/v1/ai/evaluate-speaking"
        with patch.dict(os.environ, AI_ENGINE_SECRET="test-service-key"), patch.dict(sys.modules, {"google.antigravity": None}):
            self.assertEqual(self.client.post(route, json={"transcript": "I read."}).status_code, 401)
            headers = {"X-AI-Engine-Key": "test-service-key"}
            response = self.client.post(route, json={"transcript": "I read."}, headers=headers)
            self.assertEqual(response.status_code, 200, response.json())
            self.assertEqual(response.json()["transcript"], "I read.")
            self.assertEqual(self.client.post(route, json={"audio_filepath": "/tmp/file.wav"}, headers=headers).status_code, 400)
