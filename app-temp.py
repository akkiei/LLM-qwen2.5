import asyncio
import subprocess
from typing import Optional

import modal
from flask import Flask, jsonify, request

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL = "qwen2.5:1.5b"
MODEL_DIR = "/ollama_models"
OLLAMA_PORT = 11434
OLLAMA_VERSION = "0.6.5"

# ── Output JSON Schema (same for all product types) ───────────────────────────
#
# {
#   "product_type": "medication | food | makeup | unknown",
#   "product_name": "string | null",
#   "brand": "string | null",
#   "ingredients": ["string", ...],
#   "warnings_and_allergens": ["string", ...],
#   "usage_directions": "string | null",
#   "expiry_date": "string | null",
#   "batch_info": "string | null",
#   "manufacturer": "string | null",
#   "prescription": {
#     "required": true | false | null,
#     "dosage": "string | null",
#     "frequency": "string | null",
#     "prescribed_for": "string | null",
#     "prescribing_doctor": "string | null",
#     "patient_name": "string | null",
#     "refills": "string | null"
#   },
#   "nutritional_facts": {
#     "serving_size": "string | null",
#     "calories": "string | null",
#     "nutrients": { "nutrient_name": "value_with_unit" }
#   },
#   "confidence": "high | medium | low",
#   "raw_issues": ["notes on unreadable or ambiguous parts"]
# }

SYSTEM_PROMPT = """You are a precise product label parser. You receive raw OCR text scanned from physical product labels — which may include medications, food items, or cosmetics/makeup.

Your job is to extract structured information and return it ONLY as a valid JSON object. No explanation, no markdown, no extra text — just raw JSON.

Use this exact schema for ALL product types:

{
  "product_type": "<medication | food | makeup | unknown>",
  "product_name": "<string or null>",
  "brand": "<string or null>",
  "ingredients": ["<ingredient 1>", "<ingredient 2>"],
  "warnings_and_allergens": ["<warning or allergen>"],
  "usage_directions": "<string or null>",
  "expiry_date": "<string or null>",
  "batch_info": "<string or null>",
  "manufacturer": "<string or null>",
  "prescription": {
    "required": <true | false | null>,
    "dosage": "<string or null>",
    "frequency": "<string or null>",
    "prescribed_for": "<string or null>",
    "prescribing_doctor": "<string or null>",
    "patient_name": "<string or null>",
    "refills": "<string or null>"
  },
  "nutritional_facts": {
    "serving_size": "<string or null>",
    "calories": "<string or null>",
    "nutrients": {}
  },
  "confidence": "<high | medium | low>",
  "raw_issues": ["<note any unreadable or ambiguous parts>"]
}

Rules:
- Always return valid JSON. Never return anything outside the JSON object.
- Use null for fields not present in the label — never omit fields from the schema.
- For medications: fill prescription block as much as possible. If "Rx", "prescription only", or doctor/patient info is present, set prescription.required to true.
- For food items: fill nutritional_facts. Set prescription fields to null.
- For makeup/cosmetics: focus on ingredients and warnings. Set prescription and nutritional_facts values to null.
- If OCR text is garbled, make your best guess and note the issue in raw_issues.
- Set confidence to "high" if most fields are clearly readable, "medium" if some are ambiguous, "low" if OCR quality is very poor.
- Fix obvious OCR errors before extracting (e.g. "0" vs "O", "1" vs "l", broken words, extra spaces).
- Ingredients must be an array of individual items, not a single comma-separated string."""

# ── Modal Image ───────────────────────────────────────────────────────────────

ollama_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates")
    .pip_install(
        "flask==3.1.0",
        "requests==2.32.3",
        "asgiref==3.8.1",
        "httpx==0.27.0",
    )
    .run_commands(
        f"OLLAMA_VERSION={OLLAMA_VERSION} curl -fsSL https://ollama.com/install.sh | sh",
        f"mkdir -p {MODEL_DIR}",
    )
    .env(
        {
            "OLLAMA_HOST": f"0.0.0.0:{OLLAMA_PORT}",
            "OLLAMA_MODELS": MODEL_DIR,
        }
    )
)

# ── Modal App ─────────────────────────────────────────────────────────────────

app = modal.App("flask-ollama-label-parser", image=ollama_image)

model_volume = modal.Volume.from_name("ollama-qwen-models", create_if_missing=True)

# ── Flask App ─────────────────────────────────────────────────────────────────

flask_app = Flask(__name__)


def call_ollama(raw_ocr_text: str) -> dict:
    """
    Send raw OCR text to Ollama with the label parsing system prompt.
    Returns a parsed dict or an error dict.
    """
    import json
    import requests as http

    payload = {
        "model": MODEL,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": f"Parse this product label OCR text:\n\n{raw_ocr_text}",
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,  # low temp = deterministic, better for structured JSON output
            "top_p": 0.9,
        },
    }

    response = http.post(
        f"http://localhost:{OLLAMA_PORT}/api/chat",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    raw_content = response.json()["message"]["content"].strip()

    # Strip markdown code fences if model wraps response in ```json ... ```
    if raw_content.startswith("```"):
        raw_content = raw_content.split("```")[1]
        if raw_content.startswith("json"):
            raw_content = raw_content[4:]
        raw_content = raw_content.strip()

    try:
        return json.loads(raw_content)
    except json.JSONDecodeError as e:
        return {
            "error": "Failed to parse model response as JSON",
            "detail": str(e),
            "raw_response": raw_content,
        }


@flask_app.get("/health")
def health():
    """Health check."""
    return jsonify({"status": "ok", "model": MODEL})


@flask_app.post("/parse")
def parse_label():
    """
    Parse raw OCR text from any product label into structured JSON.

    Request body:
        { "text": "<raw OCR scanned text>" }

    Response — unified schema for all product types:
        {
            "product_type": "medication | food | makeup | unknown",
            "product_name": "...",
            "brand": "...",
            "ingredients": ["..."],
            "warnings_and_allergens": ["..."],
            "usage_directions": "...",
            "expiry_date": "...",
            "batch_info": "...",
            "manufacturer": "...",
            "prescription": {
                "required": true | false | null,
                "dosage": "...",
                "frequency": "...",
                "prescribed_for": "...",
                "prescribing_doctor": "...",
                "patient_name": "...",
                "refills": "..."
            },
            "nutritional_facts": {
                "serving_size": "...",
                "calories": "...",
                "nutrients": { "Fat": "2g", "Sodium": "140mg", ... }
            },
            "confidence": "high | medium | low",
            "raw_issues": ["..."]
        }
    """
    body = request.get_json(force=True)
    text: Optional[str] = body.get("text")

    if not text or not text.strip():
        return jsonify({"error": "text field is required"}), 400

    if len(text) > 10_000:
        return jsonify({"error": "text too long, max 10000 characters"}), 400

    result = call_ollama(text)

    if "error" in result:
        return jsonify(result), 500

    return jsonify(result), 200


# ── Modal Class ───────────────────────────────────────────────────────────────

@app.cls(
    gpu="T4",
    volumes={MODEL_DIR: model_volume},
    timeout=60 * 5,
    container_idle_timeout=60,          # scale to zero after 1 min idle
    allow_concurrent_inputs=4,          # 4 requests share one container
)
class OllamaFlaskServer:
    ollama_process: subprocess.Popen | None = None

    @modal.enter()
    async def start(self):
        """Start Ollama server and pull model on cold start."""
        print("Starting Ollama server...")
        self.ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print(f"Ollama PID: {self.ollama_process.pid}")

        await self._wait_for_ollama()

        print(f"Checking for model: {MODEL}")
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)

        if MODEL not in result.stdout:
            print(f"Pulling {MODEL}...")
            pull = await asyncio.create_subprocess_exec("ollama", "pull", MODEL)
            await pull.wait()
            print(f"{MODEL} pulled successfully")
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, model_volume.commit)
            print("Volume committed")
        else:
            print(f"{MODEL} already cached — skipping pull")

    async def _wait_for_ollama(self, timeout: int = 60, interval: float = 2.0):
        """Poll until Ollama HTTP server is accepting connections."""
        import time
        import httpx

        start = time.time()
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    r = await client.get(
                        f"http://localhost:{OLLAMA_PORT}/api/version",
                        timeout=3,
                    )
                    if r.status_code == 200:
                        print("Ollama is ready")
                        return
            except Exception:
                pass

            if time.time() - start > timeout:
                raise TimeoutError("Ollama failed to start within timeout")

            print("Waiting for Ollama...")
            await asyncio.sleep(interval)

    @modal.exit()
    def stop(self):
        """Gracefully shut down Ollama on container exit."""
        if self.ollama_process and self.ollama_process.poll() is None:
            print("Stopping Ollama...")
            self.ollama_process.terminate()
            try:
                self.ollama_process.wait(timeout=10)
                print("Ollama stopped")
            except subprocess.TimeoutExpired:
                self.ollama_process.kill()
                self.ollama_process.wait()

    @modal.asgi_app()
    def serve(self):
        """Bridge Flask WSGI to Modal ASGI."""
        from asgiref.wsgi import WsgiToAsgi
        return WsgiToAsgi(flask_app)