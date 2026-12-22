"""The live path, checked against a small server that answers like Ollama. No real model is used."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.messages import HumanMessage
from runbook_rag.embeddings import HashingEmbeddings

from triage_agent import benchmark
from triage_agent.config import Settings
from triage_agent.graph import build_graph, triage
from triage_agent.stub import RuleBasedStubModel


@pytest.fixture()
def server():
    class Server(HTTPServer):
        broken = False
        chats: list = []
        keys: set = set()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            raw = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            names = ["qwen3:8b", "nomic-embed-text:latest", "qwen3-embedding:0.6b"]
            self.reply({"object": "list", "data": [{"id": n} for n in names]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.keys.add(self.headers["Authorization"])
            if self.path.endswith("/embeddings"):
                texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
                if not all(isinstance(t, str) for t in texts):
                    self.send_error(400)
                    return
                vectors = HashingEmbeddings().embed_documents(texts)
                self.reply({"object": "list", "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
                            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]})
                return
            self.server.chats.append(body)
            prompt = HumanMessage(body["messages"][0]["content"])
            text = "Sorry, I am not sure" if self.server.broken else RuleBasedStubModel().invoke([prompt]).content
            self.reply({"id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": f"<think>\nP1?\n</think>\n{text}"}}],
                        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}})

        def log_message(self, *args):
            pass

    httpd = Server(("127.0.0.1", 0), Handler)
    httpd.chats, httpd.keys = [], set()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/v1/"
    yield httpd
    httpd.shutdown()


def live_settings(url: str) -> Settings:
    return Settings(provider="openai", model="qwen3:8b", base_url=url, reasoning_effort="none", json_mode=True)


def test_ticket_runs_through_a_local_server(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-key")
    result = triage(build_graph(live_settings(server.url)), "My VPN will not connect from home")
    assert result["route"] == "auto_reply"
    assert "<think>" not in result["reply"]
    classify, draft = server.chats
    assert classify["response_format"] == {"type": "json_object"}
    assert "response_format" not in draft
    assert classify["reasoning_effort"] == "none"
    # The OpenAI key must never be sent to another server.
    assert server.keys == {"Bearer ollama"}


def test_unreadable_answer_goes_to_a_person(server):
    server.broken = True
    result = triage(build_graph(live_settings(server.url)), "My VPN will not connect from home")
    assert result["route"] == "escalate"
    assert "could not be read" in result["reply"]


def test_benchmark_writes_a_report_with_both_sets(server, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    benchmark.main(["--base-url", server.url, "--output", str(tmp_path)])
    data = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert data["triage"]["main"]["cases"] == 18
    assert data["triage"]["blind"]["cases"] == 22
    assert len(data["triage"]["blind"]["details"]) == 22
    assert set(data["embeddings"]) == {"nomic-embed-text", "qwen3-embedding:0.6b"}
    # The same settings are used for both sets.
    assert data["triage"]["main"]["min_match_score"] == data["triage"]["blind"]["min_match_score"]
    assert "| Risky tickets sent to a person |" in capsys.readouterr().out


def test_benchmark_names_the_missing_model(server, tmp_path):
    with pytest.raises(SystemExit, match="ollama pull llama9"):
        benchmark.main(["--base-url", server.url, "--model", "llama9", "--output", str(tmp_path)])


def test_benchmark_explains_when_the_server_is_off(tmp_path):
    with pytest.raises(SystemExit, match="Is Ollama running"):
        benchmark.main(["--base-url", "http://127.0.0.1:9/v1/", "--output", str(tmp_path)])
