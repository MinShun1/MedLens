"""The real google-genai SDK, talking to a local HTTP server instead of Google.

These tests check what actually goes over the wire. They never contact the Gemini API.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from src.chatbot import AnswerError, MedicalChatbot
from src.prompt import SYSTEM_PROMPT


class FakeGeminiServer(BaseHTTPRequestHandler):
    # Shared by every request the server handles; the fixture resets both before each test.
    requests: ClassVar[list] = []
    statuses: ClassVar[list] = []  # status codes to return, in order; 200 once the list is empty

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            reply = {"error": {"code": status, "message": "simulated", "status": "SIMULATED"}}
        elif "mbed" in self.path:
            vector = [0.0] * 3072
            vector[0] = 1.0
            reply = {"embedding": {"values": vector}, "embeddings": [{"values": vector}]}
        else:
            reply = {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "Wire answer"}]}, "finishReason": "STOP"}
                ]
            }
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server(monkeypatch):
    FakeGeminiServer.requests, FakeGeminiServer.statuses = [], []
    httpd = HTTPServer(("127.0.0.1", 0), FakeGeminiServer)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{httpd.server_port}")
    yield FakeGeminiServer
    httpd.shutdown()


@pytest.fixture
def wire_bot(server, kb):
    return MedicalChatbot.from_api_key("test-key", kb)


def generate_bodies(server):
    return [body for path, body in server.requests if "generateContent" in path]


def test_system_instruction_and_wrapped_records_go_over_the_wire(server, wire_bot):
    answer = wire_bot.ask("What is hypertension?")
    assert answer.text == "Wire answer"
    paths = [path for path, _ in server.requests]
    assert len(paths) == 2 and "mbed" in paths[0] and "generateContent" in paths[1]

    body = generate_bodies(server)[0]
    assert body["systemInstruction"]["parts"][0]["text"] == SYSTEM_PROMPT
    user_text = body["contents"][0]["parts"][0]["text"]
    assert user_text.startswith("Retrieved documents:")
    assert user_text.count("<record ") == 7
    assert "Safety Rules" not in user_text


def test_patient_question_sends_a_summary_and_stays_within_budget(server, wire_bot):
    wire_bot.ask("Who is Amit Singh?")
    user_text = generate_bodies(server)[0]["contents"][0]["parts"][0]["text"]
    assert '<patient_summary patient="Amit Singh" records="107">' in user_text
    assert user_text.count("<record ") == 10
    assert len(user_text) < 30_000


def test_a_temporary_failure_is_retried(server, wire_bot):
    server.statuses = [503]
    answer = wire_bot.ask("Summarize med_doc_bill_100001_noisy.jpg")
    assert answer.text == "Wire answer"
    assert len(generate_bodies(server)) == 2  # filenames are looked up, so no embedding request


def test_an_invalid_key_is_not_retried_and_is_explained(server, wire_bot):
    server.statuses = [400] * 5
    with pytest.raises(AnswerError, match="API key"):
        wire_bot.ask("Summarize med_doc_bill_100001_noisy.jpg")
    assert len(server.requests) == 1
