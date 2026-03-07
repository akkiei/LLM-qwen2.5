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

if [ "$MODE" = "run" ]; then
    warn "Test mode — not a persistent deployment..."
    modal run app.py

elif [ "$MODE" = "deploy" ]; then
    log "Deploying to Modal..."
    modal deploy app.py

    echo ""
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}  Deployment complete!${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "  Find your live URL at: https://modal.com/apps"
    echo ""
    echo "  ── Endpoints ────────────────────────────────────────────────"
    echo ""
    echo "  Health check:"
    echo "    curl https://<your-modal-url>/health"
    echo ""
    echo "  Parse a medication label:"
    echo '    curl -X POST https://<your-modal-url>/parse \'
    echo '      -H "Content-Type: application/json" \'
    echo '      -d '"'"'{"text": "Amoxicillin 500mg Capsules. Rx Only. Take 1 capsule 3 times daily. Dr. John Smith. Patient: Jane Doe. Exp: 12/2025"}'"'"
    echo ""
    echo "  Parse a food label:"
    echo '    curl -X POST https://<your-modal-url>/parse \'
    echo '      -H "Content-Type: application/json" \'
    echo '      -d '"'"'{"text": "Organic Peanut Butter. Ingredients: Peanuts, Salt. Serving size 2 tbsp. Calories 190. Fat 16g. Sodium 140mg."}'"'"
    echo ""
    echo "  Parse a makeup/cosmetics label:"
    echo '    curl -X POST https://<your-modal-url>/parse \'
    echo '      -H "Content-Type: application/json" \'
    echo '      -d '"'"'{"text": "Neutrogena Hydro Boost. Water Gel Moisturizer. Ingredients: Water, Dimethicone, Glycerin. Warning: Avoid contact with eyes."}'"'"
    echo ""
    echo -e "  ── ${YELLOW}Free tier usage${NC} ──────────────────────────────────────────"
    echo "  GPU:     T4 @ ~\$0.59/hr"
    echo "  Budget:  \$30/month = ~50 GPU hrs free"
    echo "  Idle:    scales to zero after 1 min (no idle billing)"
    echo ""
else
    error "Unknown mode '$MODE'. Use: ./deploy.sh [deploy|run]"
fi