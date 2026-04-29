#!/bin/bash

# ── Label Parser (Flask + Ollama qwen2.5:1.5b) on Modal ──────────────────────
# Free Starter plan: $30/month credits, T4 GPU ~$0.59/hr = ~50 hrs free/month
# Usage: ./deploy.sh [deploy|run]
# -----------------------------------------------------------------------------

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log()   { echo -e "${GREEN}[deploy]${NC} $1"; }
warn()  { echo -e "${YELLOW}[warn]${NC} $1"; }
error() { echo -e "${RED}[error]${NC} $1"; exit 1; }

# ── 1. Check Python 3.11+ ─────────────────────────────────────────────────────

log "Checking Python version..."
if ! python3 -c "import sys; exit(0 if sys.version_info >= (3,11) else 1)" 2>/dev/null; then
    error "Python 3.11+ is required. Please upgrade Python."
fi
log "Python $(python3 --version | awk '{print $2}') ✓"

# ── 2. Install dependencies ───────────────────────────────────────────────────

log "Installing dependencies..."
pip install modal flask==3.1.0 requests==2.32.3 asgiref==3.8.1 httpx==0.27.0 -q
log "Dependencies installed ✓"

# ── 3. Modal authentication ───────────────────────────────────────────────────

log "Checking Modal authentication..."
if ! modal token show &>/dev/null; then
    warn "Not logged in. Running 'modal setup'..."
    modal setup
fi
log "Modal authenticated ✓"

# ── 4. Deploy or test ─────────────────────────────────────────────────────────

MODE=${1:-"deploy"}
TARGET=${2:-"all"}   # all | parser | embed

deploy_app() {
    local file=$1
    local label=$2
    log "Deploying $label ($file)..."
    modal deploy "$file"
    log "$label deployed ✓"
}

run_app() {
    local file=$1
    warn "Test mode — not a persistent deployment ($file)..."
    modal run "$file"
}

if [ "$MODE" = "run" ]; then
    case "$TARGET" in
        parser) run_app app.py ;;
        embed)  run_app embed_app.py ;;
        all)    run_app app.py; run_app embed_app.py ;;
        *)      error "Unknown target '$TARGET'. Use: parser | embed | all" ;;
    esac

elif [ "$MODE" = "deploy" ]; then
    case "$TARGET" in
        parser) deploy_app app.py "Label Parser" ;;
        embed)  deploy_app embed_app.py "Embed Server" ;;
        all)
            deploy_app app.py "Label Parser"
            deploy_app embed_app.py "Embed Server"
            ;;
        *)      error "Unknown target '$TARGET'. Use: parser | embed | all" ;;
    esac

    echo ""
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}  Deployment complete!${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "  Find your live URLs at: https://modal.com/apps"
    echo ""
    echo "  ── Label Parser endpoints ───────────────────────────────────"
    echo "    GET  https://<parser-url>/health"
    echo "    POST https://<parser-url>/label"
    echo "    POST https://<parser-url>/ingredients"
    echo "    POST https://<parser-url>/prescription"
    echo "    POST https://<parser-url>/lab-report"
    echo ""
    echo "  ── Embed Server endpoints ───────────────────────────────────"
    echo "    GET  https://<embed-url>/health"
    echo "    POST https://<embed-url>/embed"
    echo '      body: {"text": "<string to embed>"}'
    echo ""
    echo -e "  ── ${YELLOW}Free tier usage${NC} ──────────────────────────────────────────"
    echo "  GPU:     T4 @ ~\$0.59/hr (each app scales independently)"
    echo "  Budget:  \$30/month = ~50 GPU hrs free"
    echo "  Idle:    scales to zero after 1 min (no idle billing)"
    echo ""
else
    error "Unknown mode '$MODE'. Use: ./deploy.sh [deploy|run] [all|parser|embed]"
fi