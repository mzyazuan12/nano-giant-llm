#!/bin/bash
# Complete build pipeline for Nano-Giant LLM
# This script automates all phases of building the model

set -e  # Exit on error

echo "🚀 Nano-Giant LLM Build Pipeline"
echo "=================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check prerequisites
echo -e "${BLUE}📋 Checking prerequisites...${NC}"
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi

# Activate virtual environment if it exists
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -d "$PROJECT_ROOT/venv" ]; then
    echo "🔧 Activating virtual environment..."
    source "$PROJECT_ROOT/venv/bin/activate"
    PYTHON_CMD="python"
    PIP_CMD="pip"
else
    PYTHON_CMD="python3"
    PIP_CMD="python3 -m pip"
fi

if ! $PYTHON_CMD -c "import mlx" 2>/dev/null; then
    echo "⚠️  MLX not installed. Installing dependencies..."
    $PIP_CMD install -r requirements.txt
fi

echo -e "${GREEN}✅ Prerequisites check passed${NC}"
echo ""

# Phase 1: Merge Model
echo -e "${BLUE}📦 Phase 1: Merging Model (Depth Up-Scaling)${NC}"
$PYTHON_CMD scripts/merge_model.py \
    --config merge_config.yml \
    --output ./models/nano-giant-base

if [ ! -d "./models/nano-giant-base" ]; then
    echo "❌ Model merge failed"
    exit 1
fi

echo -e "${GREEN}✅ Phase 1 complete${NC}"
echo ""

# Phase 2: Prepare Data
echo -e "${BLUE}📚 Phase 2: Preparing Reasoning Data${NC}"
$PYTHON_CMD scripts/prepare_reasoning_data.py \
    --datasets orca-math \
    --output ./data/combined_reasoning.jsonl

if [ ! -f "./data/combined_reasoning.jsonl" ]; then
    echo "❌ Data preparation failed"
    exit 1
fi

echo -e "${GREEN}✅ Phase 2 complete${NC}"
echo ""

# Phase 3: Fine-tune
echo -e "${BLUE}🧠 Phase 3: Fine-tuning with QLoRA${NC}"
echo -e "${YELLOW}⚠️  This may take several hours depending on your hardware${NC}"
$PYTHON_CMD scripts/train_qlora.py \
    --model ./models/nano-giant-base \
    --data ./data/combined_reasoning.jsonl \
    --output ./models/nano-giant-trained \
    --lora-layers 16 \
    --batch-size 4 \
    --epochs 3

if [ ! -d "./models/nano-giant-trained" ]; then
    echo "❌ Training failed"
    exit 1
fi

echo -e "${GREEN}✅ Phase 3 complete${NC}"
echo ""

# Optional: Quantize
read -p "Quantize model to 4-bit? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${BLUE}🔧 Quantizing model...${NC}"
    $PYTHON_CMD scripts/quantize_model.py \
        --model ./models/nano-giant-trained \
        --output ./models/nano-giant-4bit \
        --bits 4
    echo -e "${GREEN}✅ Quantization complete${NC}"
fi

echo ""
echo -e "${GREEN}🎉 Build pipeline complete!${NC}"
echo ""
echo "To test your model, run:"
echo "  $PYTHON_CMD scripts/tree_of_thoughts.py --model ./models/nano-giant-trained"

