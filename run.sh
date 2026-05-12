#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  AutoServe OCR — Startup Script
#  Car Service Invoice Extraction System v2.0
# ─────────────────────────────────────────────────────────────

set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BOLD='\033[1m'
RESET='\033[0m'

echo ""
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${CYAN}${BOLD}   🔧  AutoServe OCR  —  Invoice Intelligence ${RESET}"
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo ""

# ── Check Python ──────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo -e "${RED}✗ Python 3 not found. Please install Python 3.9+${RESET}"
  exit 1
fi
PYVER=$(python3 --version)
echo -e "${GREEN}✓ ${PYVER}${RESET}"

# ── Check Tesseract ───────────────────────────────────────────
if command -v tesseract &>/dev/null; then
  TESSVER=$(tesseract --version 2>&1 | head -1)
  echo -e "${GREEN}✓ ${TESSVER}${RESET}"
else
  echo -e "${YELLOW}⚠  Tesseract not found. Install: sudo apt install tesseract-ocr (Linux) or brew install tesseract (Mac)${RESET}"
fi

# ── Install dependencies ──────────────────────────────────────
echo ""
echo -e "${YELLOW}📦 Installing Python dependencies...${RESET}"
pip install -r requirements.txt -q --break-system-packages 2>/dev/null || \
pip install -r requirements.txt -q

echo -e "${GREEN}✓ Dependencies ready${RESET}"

# ── Create uploads dir ────────────────────────────────────────
mkdir -p backend/uploads
echo -e "${GREEN}✓ Uploads directory ready${RESET}"

# ── Launch ────────────────────────────────────────────────────
echo ""
echo -e "${CYAN}${BOLD}🚀 Launching AutoServe OCR server...${RESET}"
echo -e "${CYAN}   Open your browser at: ${BOLD}http://localhost:8000${RESET}"
echo -e "${CYAN}   API docs at:          ${BOLD}http://localhost:8000/docs${RESET}"
echo -e "${CYAN}   Press Ctrl+C to stop${RESET}"
echo ""

python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir "$PWD"
