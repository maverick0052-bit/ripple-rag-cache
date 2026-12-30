import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from ripple import llm
from ripple.prompts import parse_verdict


@pytest.fixture
def server(monkeypatch):
    """A fake provider: replies with the queued (status, retry-after) pairs, then with 200."""
    queue = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            status, retry = queue.pop(0) if queue else (200, None)
            self.send_response(status)
            if retry: self.send_header("retry-after", retry)
            self.end_headers()
            self.wfile.write(json.dumps({"usage": {"prompt_tokens": 1000, "completion_tokens": 100},
                                         "choices": [{"message": {"content": " hi "}}]}).encode())
        def log_message(self, *a): pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "BASE_URL", f"http://127.0.0.1:{s.server_port}")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    yield queue
    s.shutdown()


def test_waits_on_429_and_keeps_the_wait_out_of_latency(server):
    server.append((429, "7"))
    r = llm.chat("openai/gpt-oss-120b", "x")
    assert (r["text"], r["wait_s"]) == ("hi", 7.5) and r["latency_s"] < 5
    assert r["cost_usd"] == pytest.approx((1000 * .33 + 100 * .71) / 1e6)


def test_many_short_waits_are_not_a_failure(server):
    server += [(429, "2")] * 9
    assert llm.chat("m", "x")["wait_s"] == 22.5


def test_long_wait_stops_the_run(server):
    server.append((429, "800"))
    with pytest.raises(llm.LimitReached):
        llm.chat("m", "x")


def test_bad_request_is_not_retried(server):
    server += [(400, None)]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        llm.chat("m", "x")


def test_env_file_does_not_replace_a_set_variable(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_bytes(b"\xef\xbb\xbfRIPPLE_A=\"one\"\r\nRIPPLE_B=two\r\n")
    monkeypatch.setenv("RIPPLE_B", "kept"); monkeypatch.setenv("RIPPLE_A", "")
    llm.load_env(f)
    assert (llm.os.environ["RIPPLE_A"], llm.os.environ["RIPPLE_B"]) == ("one", "kept")


def test_unclear_verdict_is_not_sure():
    assert parse_verdict("**now_wrong**\nbecause") == "now_wrong"
    assert parse_verdict("Still correct.") == "still_correct"
    assert parse_verdict("hmm") == "not_sure"


def test_429_without_a_wait_time_stops_soon(server):
    server += [(429, None)] * 50
    with pytest.raises(llm.LimitReached):
        llm.chat("m", "x")
    assert len(server) > 40


def test_malformed_reply_is_a_runtime_error(server, monkeypatch):
    monkeypatch.setattr(llm.json, "load", lambda r: {"choices": []})
    with pytest.raises(RuntimeError, match="malformed"):
        llm.chat("m", "x")
