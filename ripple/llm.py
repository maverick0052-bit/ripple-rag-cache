"""One chat function for any OpenAI-compatible provider. Settings come from the environment or .env."""
import json, os, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
PRICES = json.loads(Path(__file__).with_name("prices.json").read_text(encoding="utf-8"))["models"]


class LimitReached(Exception):
    """The provider asks for a longer wait than MAX_WAIT: normally the daily limit."""
    def __init__(self, seconds):
        super().__init__(f"Provider limit reached. Try again in {seconds / 60:.0f} minutes.")
        self.seconds = seconds


def load_env(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, eq, value = line.partition("=")
            if eq and not key.strip().startswith("#") and not os.environ.get(key.strip()):
                os.environ[key.strip()] = value.strip().strip("\"'")


load_env()
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LARGE = os.environ.get("LARGE_MODEL", "openai/gpt-oss-120b")
SMALL = os.environ.get("SMALL_MODEL", "openai/gpt-oss-20b")
MAX_WAIT = 90     # seconds for one wait. A longer one means the daily limit
MAX_TOTAL = 300   # seconds of rate-limit waits for one request


def cost(model, tokens_in, tokens_out):
    """Estimated USD at list price. A model without a listed price (a local one) costs 0."""
    p = PRICES.get(model, {"input": 0, "output": 0})
    return (tokens_in * p["input"] + tokens_out * p["output"]) / 1e6


def patient_chat(*args, **kwargs):
    """For experiments: waits through the daily limit too. Groq gives back one request about every 14 minutes."""
    while True:
        try:
            return chat(*args, **kwargs)
        except LimitReached as e:
            print(time.strftime("%H:%M"), args[0], e, flush=True)
            time.sleep(e.seconds + 1)


def chat(model, prompt, max_tokens=1000, effort="low", tries=5):
    """Returns the text, tokens, latency without rate-limit waits, the waits, estimated cost and limits."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": max_tokens, "temperature": 0}
    if effort:
        body["reasoning_effort"] = effort
    request = urllib.request.Request(
        BASE_URL + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "User-Agent": "ripple/0.1",
         "Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "")})
    waited, failures = 0.0, 0
    while True:
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data, headers = json.load(r), r.headers
            usage, choice = data["usage"], data["choices"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
            failures += e.code != 429
            wait = float(e.headers.get("retry-after") or (MAX_WAIT if e.code == 429 else 2 ** failures))
            if wait > MAX_WAIT or waited > MAX_TOTAL:
                raise LimitReached(wait) from None
        except (urllib.error.URLError, TimeoutError):
            failures += 1
            wait = 2 ** failures
        except (ValueError, KeyError, IndexError):
            raise RuntimeError(f"{model} sent a malformed reply") from None
        if failures == tries:
            raise RuntimeError(f"No answer from {model} after {tries} tries")
        time.sleep(wait + 0.5)
        waited += wait + 0.5
    latency = time.perf_counter() - start
    return dict(text=(choice["message"].get("content") or "").strip(), model=model,
                finish=choice.get("finish_reason"), tokens_in=usage["prompt_tokens"],
                tokens_out=usage["completion_tokens"], latency_s=round(latency, 3), wait_s=round(waited, 1),
                cost_usd=cost(model, usage["prompt_tokens"], usage["completion_tokens"]),
                limits={k.lower(): v for k, v in headers.items() if k.lower().startswith("x-ratelimit")})
