"""
Vercel Python function:  POST /api/query   {"question": "..."}
                         ->  {"answer": "...", "cited": [..], "model": "..."}
                         GET  /api/query   ->  health check

Reads data/community_summaries.json (exported from the notebook) and answers
from those summaries with one Groq call. No third-party packages needed.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "*")   # set to your site URL to lock down
MAX_QUESTION_CHARS = 500
RATE_LIMIT_PER_MIN = 10                                  # best effort, per warm instance

# ── Load community summaries once per warm instance ───────────────────────────
_HERE = Path(__file__).resolve().parent
_CANDIDATES = [
    _HERE.parent / "data" / "community_summaries.json",
    Path.cwd() / "data" / "community_summaries.json",
]


def _load_summaries():
    for path in _CANDIDATES:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return []


SUMMARIES = _load_summaries()
CONTEXT = "\n\n".join(
    f"[C{s['id']}]\n{s['summary'].strip()}" for s in SUMMARIES if s.get("summary")
)

SYSTEM_PROMPT = (
    "You answer questions about Irish history (1912-1923) using ONLY the community "
    "briefings from a knowledge graph, provided below. Each briefing has an id like [C3].\n"
    "- Combine information across briefings into one clear, well-structured answer.\n"
    "- Remove redundancy but keep important details.\n"
    "- Cite the briefing ids you relied on in square brackets, e.g. [C3][C7].\n"
    "- If the briefings do not contain the answer, say you don't have enough information "
    "in the knowledge graph. Do not use outside knowledge."
)


class UpstreamError(Exception):
    def __init__(self, status, detail=""):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def call_groq(question: str, api_key: str) -> dict:
    body = json.dumps({
        "model": MODEL,
        "temperature": 0,
        "reasoning_effort": "low",          # gpt-oss: low/medium/high
        "max_completion_tokens": 4096,      # includes reasoning tokens
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Community briefings:\n\n{CONTEXT}\n\nQuestion: {question}\n\nFinal Answer:"},
        ],
    }).encode("utf-8")

    for attempt in range(3):
        req = urllib.request.Request(
            GROQ_URL, data=body, method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                # Groq sits behind Cloudflare, which can block the default Python-urllib agent
                "User-Agent": "graphrag-vercel/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            if e.code == 429 and attempt < 2:
                try:
                    wait = min(float(e.headers.get("retry-after", 2)), 15)
                except ValueError:
                    wait = 2
                time.sleep(wait)
                continue
            raise UpstreamError(e.code, detail)
        except urllib.error.URLError as e:
            raise UpstreamError(502, str(e.reason))
    raise UpstreamError(429, "rate limited")


# ── Tiny per-IP rate limiter (resets when the instance is recycled) ───────────
_hits: dict = {}


def _rate_limited(ip: str) -> bool:
    now = time.time()
    recent = [t for t in _hits.get(ip, []) if now - t < 60]
    recent.append(now)
    _hits[ip] = recent
    return len(recent) > RATE_LIMIT_PER_MIN


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        self._send(200, {"ok": True, "communities": len(SUMMARIES), "model": MODEL})

    def do_POST(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            return self._send(500, {"error": "Server is missing GROQ_API_KEY."})
        if not SUMMARIES:
            return self._send(500, {"error": "No community summaries found on the server."})

        ip = (self.headers.get("x-forwarded-for", "").split(",")[0].strip()
              or self.client_address[0])
        if _rate_limited(ip):
            return self._send(429, {"error": "Too many questions. Please wait a minute."})

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 4096:
                return self._send(413, {"error": "Request too large."})
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": "Body must be JSON: {\"question\": \"...\"}"})

        question = str(payload.get("question", "")).strip()
        if not question:
            return self._send(400, {"error": "Please include a question."})
        if len(question) > MAX_QUESTION_CHARS:
            return self._send(400, {"error": f"Question is limited to {MAX_QUESTION_CHARS} characters."})

        try:
            result = call_groq(question, api_key)
            answer = (result["choices"][0]["message"].get("content") or "").strip()
        except UpstreamError as e:
            if e.status == 429:
                return self._send(429, {"error": "The language model is busy. Try again shortly."})
            return self._send(502, {"error": f"Model request failed ({e.status})."})
        except (KeyError, IndexError):
            return self._send(502, {"error": "Unexpected response from the model."})

        if not answer:
            return self._send(502, {"error": "The model returned an empty answer. Try again."})

        cited = sorted(set(re.findall(r"\[C(\w+)\]", answer)))
        self._send(200, {"answer": answer, "cited": cited, "model": MODEL})


if __name__ == "__main__":          # local test without the Vercel CLI: python api/query.py
    from http.server import HTTPServer
    print("Serving on http://localhost:3000/api/query")
    HTTPServer(("", 3000), handler).serve_forever()