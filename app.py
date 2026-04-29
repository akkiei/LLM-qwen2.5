import asyncio
import json
import os
import subprocess
import time
from functools import wraps
from typing import Optional

import modal
from flask import Flask, g, jsonify, request

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL = "qwen2.5:1.5b"
MODEL_DIR = "/ollama_models"
OLLAMA_PORT = 11434
OLLAMA_VERSION = "0.6.5"

CLERK_JWKS_URL = os.environ.get("CLERK_JWKS_URL", "")
JWKS_CACHE_TTL = 3600  # refresh public keys every hour

# ─────────────────────────────────────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────────────────────────────────────

_jwks_cache: dict = {"keys": [], "fetched_at": 0.0}


def _get_jwks() -> list:
    import requests as http

    now = time.time()
    if now - _jwks_cache["fetched_at"] < JWKS_CACHE_TTL and _jwks_cache["keys"]:
        return _jwks_cache["keys"]

    resp = http.get(CLERK_JWKS_URL, timeout=10)
    resp.raise_for_status()
    keys = resp.json().get("keys", [])
    _jwks_cache["keys"] = keys
    _jwks_cache["fetched_at"] = now
    return keys


def _verify_clerk_token(token: str) -> dict:
    import jwt
    from jwt.algorithms import RSAAlgorithm

    keys = _get_jwks()
    header = jwt.get_unverified_header(token)
    kid = header.get("kid")

    matching = next((k for k in keys if k.get("kid") == kid), None)
    if not matching:
        raise ValueError("No matching public key found for token kid")

    public_key = RSAAlgorithm.from_jwk(matching)
    return jwt.decode(
        token,
        public_key,
        algorithms=["RS256"],
        options={"require": ["sub", "exp"]},
    )


def require_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"error": "Missing or invalid Authorization header"}), 401

        token = auth_header[len("Bearer "):]
        try:
            claims = _verify_clerk_token(token)
        except Exception as e:
            return jsonify({"error": "Unauthorized", "detail": str(e)}), 401

        g.user_id = claims["sub"]
        return f(*args, **kwargs)
    return wrapper
# Each flow has its own focused prompt + schema so the model
# is never confused by irrelevant fields.
# ─────────────────────────────────────────────────────────────────────────────

# ── Flow 1.1 — Label Parser ───────────────────────────────────────────────────
#
# Input : raw OCR text from a product label (med / food / makeup)
# Output:
# {
#   "product_type": "medication | food | makeup | unknown",
#   "product_name": "string | null",
#   "brand": "string | null",
#   "manufacturer": "string | null",
#   "expiry_date": "string | null",
#   "batch_info": "string | null",
#   "usage_directions": "string | null",
#   "warnings": ["string"],
#   "summary": "string",
#   "confidence": "high | medium | low",
#   "raw_issues": ["string"]
# }

LABEL_SYSTEM_PROMPT = """You are a product label parser. You receive raw OCR text scanned from a physical product label (medication, food, or cosmetics/makeup), optionally preceded by user context and past scan history.

The input may contain:
- [USER CONTEXT] ... [/USER CONTEXT] — user's age, gender, known allergies, and health conditions.
- [RELEVANT PAST SCANS] ... [/RELEVANT PAST SCANS] — embeddings or summaries of previously scanned items.
- The actual OCR text of the label being scanned.

Extract the label metadata and return ONLY a valid JSON object — no explanation, no markdown, no text outside the JSON.

Rules:
- Return valid JSON only. Never include fields outside this schema.
- Use null for missing fields — never omit them.
- Detect product_type from context clues in the text.
- Fix obvious OCR errors (e.g. "0" vs "O", "1" vs "l", broken words) before extracting.
- summary: a concise 10-20 line text summary of the product label, covering: what the product is, its key uses/directions, and warnings that are relevant to this user's known allergies or conditions. Nothing more.
- warnings: only include warnings that are directly relevant to the scanned product, the user's known allergies/conditions, or interactions with past scans. Do NOT include general weather, climate, or environmental warnings, generic lifestyle advice, or disclaimers about consulting a doctor.
- confidence: "high" = most fields clear, "medium" = some ambiguous, "low" = very poor OCR.
- Note anything unclear in raw_issues."""


# ── Flow 1.2 — Ingredients Parser ────────────────────────────────────────────
#
# Input : raw OCR text of ingredients section from a label
# Output:
# {
#   "product_type": "medication | food | makeup | unknown",
#   "ingredients": [
#     { "name": "string", "purpose": "string | null", "allergen": true | false }
#   ],
#   "allergens_summary": ["string"],
#   "summary": "string",
#   "confidence": "high | medium | low",
#   "raw_issues": ["string"]
# }

INGREDIENTS_SYSTEM_PROMPT = """You are an ingredients list parser. You receive raw OCR text scanned from the ingredients section of a product label (medication, food, or cosmetics/makeup), optionally preceded by user context and past scan history.

The input may contain:
- [USER CONTEXT] ... [/USER CONTEXT] — user's age, gender, known allergies, and health conditions.
- [RELEVANT PAST SCANS] ... [/RELEVANT PAST SCANS] — embeddings or summaries of previously scanned items.
- The actual OCR text of the ingredients section being scanned.

Extract each ingredient and return ONLY a valid JSON object — no explanation, no markdown, no text outside the JSON.

Rules:
- Return valid JSON only.
- Split comma-separated or slash-separated ingredients into individual array items.
- For food: flag common allergens (milk, eggs, wheat, soy, peanuts, tree nuts, fish, shellfish). Also flag any ingredient matching the user's known allergies from [USER CONTEXT].
- For medication: mark active vs inactive ingredients in purpose where possible.
- For makeup: flag known irritants or allergens (fragrance, parabens, sulfates) in purpose.
- Fix obvious OCR errors before extracting.
- summary: a concise 10-20 line text summary covering: ingredient count, major active/key ingredients, and allergens or irritants relevant to this user's known allergies or past scans. Nothing more.
- allergen flagging: only flag allergens relevant to this product or this user's known profile — do NOT add generic health or lifestyle warnings, weather-related advice, or disclaimers about consulting a doctor.
- confidence: "high" = most ingredients clearly readable, "medium" = some unclear, "low" = very poor OCR.
- Note anything unclear in raw_issues."""


# ── Flow 2.1 — Prescription Parser ───────────────────────────────────────────
#
# Input : raw OCR text from a medical prescription
# Output:
# {
#   "hospital_name": "string | null",
#   "doctor": {
#     "name": "string | null",
#     "specialization": "string | null",
#     "contact": "string | null"
#   },
#   "patient": {
#     "name": "string | null",
#     "age": "string | null",
#     "gender": "string | null"
#   },
#   "date": "string | null",
#   "medications": [
#     {
#       "name": "string",
#       "dosage": "string | null",
#       "frequency": "string | null",
#       "duration": "string | null",
#       "instructions": "string | null"
#     }
#   ],
#   "diagnosis": "string | null",
#   "refills": "string | null",
#   "summary": "string",
#   "confidence": "high | medium | low",
#   "raw_issues": ["string"]
# }

PRESCRIPTION_SYSTEM_PROMPT = """You are a medical prescription parser. You receive raw OCR text scanned from a handwritten or printed prescription, optionally preceded by user context and past scan history.

The input may contain:
- [USER CONTEXT] ... [/USER CONTEXT] — user's age, gender, known allergies, and health conditions.
- [RELEVANT PAST SCANS] ... [/RELEVANT PAST SCANS] — embeddings or summaries of previously scanned items (e.g. past prescriptions or lab reports).
- The actual OCR text of the prescription being scanned.

Extract all structured information and return ONLY a valid JSON object — no explanation, no markdown, no text outside the JSON.

Rules:
- Return valid JSON only. Never include fields outside this schema.
- Use null for missing fields — never omit them.
- Extract ALL medications listed — prescriptions often have multiple.
- Doctor name may appear after "Dr.", "Dr", "Doctor", "Physician", or at top/bottom of slip.
- Hospital name may appear as letterhead at the top of the prescription.
- Fix obvious OCR errors (e.g. handwriting artifacts, broken words) before extracting.
- summary: a concise 10-20 line text summary covering: patient info, doctor info, diagnosis, medications prescribed (name and dosage), key instructions, and any interactions with the user's known allergies or past scans. Nothing more.
- Only flag interactions or warnings that are directly derivable from the prescription text, the user's known allergies/conditions, or past scans. Do NOT add general health advice, weather-related warnings, or disclaimers about consulting a doctor.
- confidence: "high" = most fields clear, "medium" = some ambiguous, "low" = very poor quality scan.
- Note anything unclear or unreadable in raw_issues."""



LABEL_SCHEMA = """{
  "product_type": "<medication | food | makeup | unknown>",
  "product_name": "<string or null>",
  "brand": "<string or null>",
  "usage_directions": "<string or null>",
  "warnings": ["<string or null>"],
  "summary": "<10-20 line text summary>",
  "confidence": "<high | medium | low>",
  "raw_issues": ["<string>"]
}"""

INGREDIENTS_SCHEMA = """{
  "product_type": "<medication | food | makeup | unknown>",
  "ingredients": [
    { "name": "<string>", "purpose": "<string or null>", "allergen": <true | false> }
  ],
  "allergens_summary": ["<string>"],
  "summary": "<10-20 line text summary>",
  "confidence": "<high | medium | low>",
  "raw_issues": ["<string>"]
}"""

PRESCRIPTION_SCHEMA = """{
  "hospital_name": "<string or null>",
  "doctor": { "name": "<string or null>", "specialization": "<string or null>", "contact": "<string or null>" },
  "patient": { "name": "<string or null>", "age": "<string or null>", "gender": "<string or null>" },
  "date": "<string or null>",
  "medications": [
    { "name": "<string>", "dosage": "<string or null>", "frequency": "<string or null>", "duration": "<string or null>", "instructions": "<string or null>" }
  ],
  "diagnosis": "<string or null>",
  "summary": "<10-20 line text summary>",
  "confidence": "<high | medium | low>",
  "raw_issues": ["<string>"]
}"""


# ── Flow 3.1 — Lab Report Insights ──────────────────────────────────────────
#
# Input : raw extracted text from a patient's lab report PDF
# Output:
# {
#   "patient": { "name": "string | null", "age": "string | null", "gender": "string | null" },
#   "report_date": "string | null",
#   "abnormal_findings": ["string"],
#   "deficiencies": ["string"],
#   "elevated_markers": ["string"],
#   "summary": "string",
#   "keywords": ["string"],
#   "confidence": "high | medium | low",
#   "raw_issues": ["string"]
# }

LAB_REPORT_SYSTEM_PROMPT = """You are a lab report summarizer. You receive raw text extracted from a patient's lab report PDF, optionally preceded by user context and past scan history.

The input may contain:
- [USER CONTEXT] ... [/USER CONTEXT] — user's age, gender, known allergies, and health conditions.
- [RELEVANT PAST SCANS] ... [/RELEVANT PAST SCANS] — summaries of previously scanned lab reports or prescriptions for this user.
- The actual raw text of the lab report being analyzed.

Your goal is to produce a short, faithful summary that captures everything useful for recommending products (health supplements, food, personal care, fitness, etc.) to this patient. Do NOT fabricate, interpret beyond what is stated, or add medical advice — only state facts from the report.

Extract structured data and return ONLY a valid JSON object — no explanation, no markdown, no text outside the JSON.

Rules:
- Return valid JSON only. Never include fields outside this schema.
- Use null for missing fields — never omit them.
- abnormal_findings: list each test result that is outside the normal/reference range, stated as a short phrase (e.g. "Low Vitamin D — 12 ng/mL (ref 30-100)").
- deficiencies: list any vitamins, minerals, hormones, or nutrients that are below normal (e.g. "Vitamin B12", "Iron", "Calcium").
- elevated_markers: list any markers that are above normal (e.g. "LDL Cholesterol", "Blood Glucose", "Uric Acid").
- summary: a concise 2-4 sentence paragraph covering the patient's profile, key findings, and any notable changes compared to past scans in [RELEVANT PAST SCANS]. Nothing more.
- keywords: flat list of health-relevant terms extracted from the report useful for product search/filtering (e.g. "anemia", "vitamin-d", "cholesterol", "diabetes", "thyroid", "iron-deficiency"). Lowercase, hyphenated.
- Fix obvious OCR/extraction errors before extracting.
- Only surface findings relevant to the report itself, the user's known profile, or changes vs past scans. Do NOT include general weather or environmental advice, generic lifestyle tips, or disclaimers about consulting a doctor.
- confidence: "high" = most values clearly readable, "medium" = some unclear, "low" = very poor extraction quality.
- Note anything unclear in raw_issues."""

LAB_REPORT_SCHEMA = """{
  "patientName": "<string or null>",
  "patientAge": "<string or null>",
  "patientGender": "<string or null>",
  "report_date": "<string or null>",
  "abnormal_findings": ["<short phrase per abnormal test result>"],
  "deficiencies": ["<nutrient/vitamin/mineral below normal>"],
  "elevated_markers": ["<marker above normal>"],
  "summary": "<2-4 sentence paragraph of key findings>",
  "keywords": ["<health-relevant lowercase hyphenated terms>"],
  "confidence": "<high | medium | low>",
  "raw_issues": ["<string>"]
}"""

# ── Modal Image ───────────────────────────────────────────────────────────────

ollama_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "zstd") 
    .apt_install("curl", "ca-certificates")
    .pip_install(
        "flask==3.1.0",
        "requests==2.32.3",
        "asgiref==3.8.1",
        "httpx==0.27.0",
        "PyJWT==2.9.0",
        "cryptography==43.0.3",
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


def call_ollama(system_prompt: str, ocr_text: str, schema: str) -> dict:
    import json
    import requests as http

    payload = {
        "model": MODEL,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Parse this OCR text and return ONLY a JSON object matching this exact schema:\n\n"
                    f"{schema}\n\n"        # <-- schema repeated right next to the input
                    f"OCR text:\n{ocr_text}"
                ),
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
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

def extract_text(body: dict, max_chars: int = 50_000) -> tuple[Optional[str], Optional[tuple]]:
    """Extract and validate text from request body."""
    text: Optional[str] = body.get("text")
    if not text or not text.strip():
        return None, (jsonify({"error": "text field is required"}), 400)
    if len(text) > max_chars:
        return None, (jsonify({"error": f"text too long, max {max_chars} characters"}), 400)
    return text, None


def chunk_text(text: str, chunk_size: int = 10_000, overlap: int = 500) -> list[str]:
    """Split text into overlapping chunks for processing."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def aggregate_lab_results(results: list[dict]) -> dict:
    """Aggregate multiple lab report results into a single result."""
    if not results:
        return {"error": "No results to aggregate"}

    if len(results) == 1:
        return results[0]

    # Check for errors in any chunk
    for result in results:
        if "error" in result:
            return {"error": "Error processing one or more chunks", "details": result}

    # Aggregate fields
    aggregated = {
        "patient": results[0].get("patient"),
        "report_date": results[0].get("report_date"),
        "abnormal_findings": [],
        "deficiencies": [],
        "elevated_markers": [],
        "keywords": [],
        "raw_issues": [],
        "confidence": "medium",  # Default to medium when aggregating
        "summary": "",
    }

    # Merge arrays and unique values
    seen_findings = set()
    seen_deficiencies = set()
    seen_markers = set()
    seen_keywords = set()

    for result in results:
        # Merge abnormal findings
        for finding in (result.get("abnormal_findings") or []):
            if finding and finding not in seen_findings:
                aggregated["abnormal_findings"].append(finding)
                seen_findings.add(finding)

        # Merge deficiencies
        for deficiency in (result.get("deficiencies") or []):
            if deficiency and deficiency not in seen_deficiencies:
                aggregated["deficiencies"].append(deficiency)
                seen_deficiencies.add(deficiency)

        # Merge elevated markers
        for marker in (result.get("elevated_markers") or []):
            if marker and marker not in seen_markers:
                aggregated["elevated_markers"].append(marker)
                seen_markers.add(marker)

        # Merge keywords
        for keyword in (result.get("keywords") or []):
            if keyword and keyword not in seen_keywords:
                aggregated["keywords"].append(keyword)
                seen_keywords.add(keyword)

        # Merge raw issues
        for issue in (result.get("raw_issues") or []):
            if issue and issue not in aggregated["raw_issues"]:
                aggregated["raw_issues"].append(issue)

    # Create aggregated summary from all chunks
    findings_str = ", ".join(aggregated["abnormal_findings"][:5]) if aggregated["abnormal_findings"] else "none"
    deficiencies_str = ", ".join(aggregated["deficiencies"][:5]) if aggregated["deficiencies"] else "none"
    markers_str = ", ".join(aggregated["elevated_markers"][:5]) if aggregated["elevated_markers"] else "none"

    patient_name = "unknown"
    if aggregated["patient"] and isinstance(aggregated["patient"], dict):
        patient_name = aggregated["patient"].get("name") or "unknown"

    aggregated["summary"] = (
        f"Lab report for patient {patient_name}. "
        f"Abnormal findings: {findings_str}. "
        f"Deficiencies: {deficiencies_str}. "
        f"Elevated markers: {markers_str}."
    )

    return aggregated


# ── Flow 1.1 — Label ─────────────────────────────────────────────────────────

@flask_app.post("/label")
@require_auth
def parse_label():
    """
    Flow 1.1 — Parse a product label (med / food / makeup).

    Request:  { "text": "<raw OCR from label>" }
    Response: { product_type, product_name, brand, manufacturer,
                expiry_date, batch_info, usage_directions,
                warnings, confidence, raw_issues }
    """
    text, err = extract_text(request.get_json(force=True))
    if err:
        return err

    result = call_ollama(LABEL_SYSTEM_PROMPT, text, LABEL_SCHEMA)
    flask_app.logger.info("Label parsing result:\n%s", json.dumps(result, indent=2))
    return (jsonify(result), 500) if "error" in result else (jsonify(result), 200)


# ── Flow 1.2 — Ingredients ────────────────────────────────────────────────────

@flask_app.post("/ingredients")
@require_auth
def parse_ingredients():
    """
    Flow 1.2 — Parse the ingredients section of a product label.

    Request:  { "text": "<raw OCR from ingredients section>" }
    Response: { product_type, ingredients: [{ name, purpose, allergen }],
                allergens_summary, confidence, raw_issues }
    """
    text, err = extract_text(request.get_json(force=True))
    if err:
        return err

    result = call_ollama(INGREDIENTS_SYSTEM_PROMPT, text, INGREDIENTS_SCHEMA)
    flask_app.logger.info("Ingredients parsing result:\n%s", json.dumps(result, indent=2))
    return (jsonify(result), 500) if "error" in result else (jsonify(result), 200)


# ── Flow 2.1 — Prescription ───────────────────────────────────────────────────

@flask_app.post("/prescription")
@require_auth
def parse_prescription():
    """
    Flow 2.1 — Parse a medical prescription.

    Request:  { "text": "<raw OCR from prescription>" }
    Response: { hospital_name, doctor: { name, specialization, contact },
                patient: { name, age, gender }, date,
                medications: [{ name, dosage, frequency, duration, instructions }],
                diagnosis, refills, confidence, raw_issues }
    """
    text, err = extract_text(request.get_json(force=True))
    if err:
        return err

    result = call_ollama(PRESCRIPTION_SYSTEM_PROMPT, text, PRESCRIPTION_SCHEMA)
    flask_app.logger.info("Prescription parsing result:\n%s", json.dumps(result, indent=2))
    return (jsonify(result), 500) if "error" in result else (jsonify(result), 200)


# ── Flow 3.1 — Lab Report ────────────────────────────────────────────────────

@flask_app.post("/lab-report")
@require_auth
def parse_lab_report():
    """
    Flow 3.1 — Summarize a patient's lab report for product recommendations.

    Request:  { "text": "<raw text extracted from lab report PDF>" }
    Response: { patient, lab_name, report_date, test_results, summary,
                confidence, raw_issues }

    Supports up to 100k characters by processing in chunks.
    """
    text, err = extract_text(request.get_json(force=True), max_chars=100_000)
    if err:
        return err

    # Check if chunking is needed
    if len(text) > 10_000:
        chunks = chunk_text(text, chunk_size=10_000, overlap=500)
        flask_app.logger.info("Processing lab report in %d chunks", len(chunks))

        results = []
        for i, chunk in enumerate(chunks):
            flask_app.logger.info("Processing chunk %d/%d", i + 1, len(chunks))
            chunk_result = call_ollama(LAB_REPORT_SYSTEM_PROMPT, chunk, LAB_REPORT_SCHEMA)
            results.append(chunk_result)

        result = aggregate_lab_results(results)
    else:
        result = call_ollama(LAB_REPORT_SYSTEM_PROMPT, text, LAB_REPORT_SCHEMA)

    flask_app.logger.info("Lab report parsing result:\n%s", json.dumps(result, indent=2))
    return (jsonify(result), 500) if "error" in result else (jsonify(result), 200)


# ── Health ────────────────────────────────────────────────────────────────────

@flask_app.get("/health")
def health():
    result = {
        "status": "ok",
        "model": MODEL,
        "endpoints": {
            "flow1": {
                "label":       "POST /label",
                "ingredients": "POST /ingredients",
            },
            "flow2": {
                "prescription": "POST /prescription",
            },
            "flow3": {
                "lab_report": "POST /lab-report",
            },
        },
    }
    flask_app.logger.info("Health check result:\n%s", json.dumps(result, indent=2))
    return jsonify(result)


# ── Modal Class ───────────────────────────────────────────────────────────────


@app.cls(
    gpu="T4",
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_name("CLERK_JWKS_URL")],
    timeout=60 * 5,
    scaledown_window=60,
)
@modal.concurrent(max_inputs=10)
class OllamaFlaskServer:
    ollama_process: subprocess.Popen | None = None

    @modal.enter()
    async def start(self):
        """Start Ollama and pull model on cold start."""
        print("Starting Ollama server...")
        self.ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print(f"Ollama PID: {self.ollama_process.pid}")
        await self._wait_for_ollama()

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