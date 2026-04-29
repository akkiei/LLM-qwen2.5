import asyncio
import subprocess
from typing import Optional

import modal
from flask import Flask, jsonify, request

# ── Constants ─────────────────────────────────────────────────────────────────

EMBED_MODEL = "nomic-embed-text"
MODEL_DIR = "/ollama_models"
OLLAMA_PORT = 11434
OLLAMA_VERSION = "0.6.5"

# ── Modal Image ───────────────────────────────────────────────────────────────

ollama_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "zstd")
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

app = modal.App("flask-ollama-embed-server", image=ollama_image)

model_volume = modal.Volume.from_name("ollama-embed-models", create_if_missing=True)

# ── Flask App ─────────────────────────────────────────────────────────────────

flask_app = Flask(__name__)


def call_ollama_embed(text: str) -> list[float]:
    import requests as http

    flask_app.logger.debug("Sending embed request to Ollama: model=%s text_len=%d", EMBED_MODEL, len(text))
    response = http.post(
        f"http://localhost:{OLLAMA_PORT}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    flask_app.logger.debug("Ollama response status: %d", response.status_code)
    flask_app.logger.debug("Ollama response body: %s", response.text[:500])
    response.raise_for_status()
    embedding = response.json()["embedding"]
    flask_app.logger.debug("Embedding dimensions: %d", len(embedding))
    return embedding


def extract_text(body: dict, max_chars: int = 10_000) -> tuple[Optional[str], Optional[tuple]]:
    text: Optional[str] = body.get("text")
    if not text or not text.strip():
        return None, (jsonify({"error": "text field is required"}), 400)
    if len(text) > max_chars:
        return None, (jsonify({"error": f"text too long, max {max_chars} characters"}), 400)
    return text, None


# ── Embed ─────────────────────────────────────────────────────────────────────

@flask_app.post("/embed")
def embed():
    """
    Generate a vector embedding for the given text.

    Request:  { "text": "<string to embed>" }
    Response: { "model": "nomic-embed-text", "embedding": [float, ...], "dimensions": int }
    """
    body = request.get_json(force=True)
    flask_app.logger.info("POST /embed — body keys: %s", list(body.keys()) if body else "None")

    text, err = extract_text(body)
    if err:
        return err

    flask_app.logger.info("Generating embedding for text of length %d", len(text))
    try:
        vector = call_ollama_embed(text)
    except Exception as e:
        flask_app.logger.error("Embedding failed: %s", str(e), exc_info=True)
        return jsonify({"error": "Embedding failed", "detail": str(e)}), 500

    flask_app.logger.info("Embedding complete — dimensions: %d", len(vector))
    return jsonify({"model": EMBED_MODEL, "embedding": vector, "dimensions": len(vector)})


# ── Health ────────────────────────────────────────────────────────────────────

@flask_app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": EMBED_MODEL,
        "endpoints": {
            "embed": "POST /embed",
        },
    })


# ── Modal Class ───────────────────────────────────────────────────────────────

@app.cls(
    gpu="T4",
    volumes={MODEL_DIR: model_volume},
    timeout=60 * 5,
    scaledown_window=60,
)
@modal.concurrent(max_inputs=20)
class OllamaEmbedServer:
    ollama_process: subprocess.Popen | None = None

    @modal.enter()
    async def start(self):
        """Start Ollama and pull embed model on cold start."""
        print("Starting Ollama server...")
        self.ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print(f"Ollama PID: {self.ollama_process.pid}")
        await self._wait_for_ollama()

        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)

        if EMBED_MODEL not in result.stdout:
            print(f"Pulling {EMBED_MODEL}...")
            pull = await asyncio.create_subprocess_exec("ollama", "pull", EMBED_MODEL)
            await pull.wait()
            print(f"{EMBED_MODEL} pulled successfully")
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, model_volume.commit)
            print("Volume committed")
        else:
            print(f"{EMBED_MODEL} already cached — skipping pull")

    async def _wait_for_ollama(self, timeout: int = 60, interval: float = 2.0):
        """Poll until Ollama HTTP server is ready."""
        import time
        import httpx

        start = time.time()
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    r = await client.get(
                        f"http://localhost:{OLLAMA_PORT}/api/version", timeout=3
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
        """Gracefully shut down Ollama."""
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
