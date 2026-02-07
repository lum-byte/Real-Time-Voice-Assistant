import requests
import time

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MODEL = "llama3.1:8b"

# Logging connection metrics
def log(status: str, msg: str = ""):
    print(f"[LLM: {status}]" + (f" - {msg}" if msg else ""))

# Timing decorator for measuring latency metrics (baseline requirement: ~2–3s total response time)
# Model options:
# llama3.1:8b  > balanced (best mix of quality + speed)
# phi3         > fast (good quality, lower latency)
# tinyllama    > ultra-fast (very low latency, lower quality)
def measure_latency(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        log(f"Response generated in {elapsed:.2f}s")
        return result
    return wrapper


# Connection check (For determining model connection)
def check_ollama_connection():
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=5)
        data = r.json()

        models = [m["name"] for m in data.get("models", [])]

        if MODEL in models:
            log("SUCCESS", f"Connected. Model '{MODEL}' ready.")
        else:
            log("ERROR", f"Connected but model '{MODEL}' not found.")

    except Exception:  # noqa
        log("ERROR", "Ollama server not reachable.")

# runs a check immediately on import
check_ollama_connection()

# Main LLM response (model used: llama3.1:8b)
@measure_latency
def generate_response(prompt: str) -> str:
    """
    Send prompt to local LLM and return response.
    """

    try:
        payload = {
            "model": MODEL,
            "prompt": "Respond conversationally in plain speech. No lists, no markdown, no bullet points. " + prompt,
            "stream": False
        }

        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        result = response.json()

        return result.get("response", "").strip()

    except Exception as e:
        print(f"[LLM ERROR]: {e}")
        return "Sorry, I encountered an error."

# Sample run
if __name__ == "__main__":
    reply = generate_response("Explain AI in one sentence.")
    print("LLM:", reply)
