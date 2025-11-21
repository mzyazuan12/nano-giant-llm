# Quick Start Guide

Get your Nano-Giant LLM running in 4 steps.

## Prerequisites Check

```bash
# Check Python version (need 3.9+)
python3 --version

# Check available memory (need 32GB+, 64GB recommended)
sysctl hw.memsize

# Authenticate with Hugging Face (for Llama 3.1 access)
huggingface-cli login
```

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Build the Model

You have two options:

### Option A: Automated Pipeline (Recommended)

```bash
./scripts/build_pipeline.sh
```

This runs all phases automatically.

### Option B: Manual Steps

```bash
# Phase 1: Merge model
python3 scripts/merge_model.py

# Phase 2: Prepare data
python3 scripts/prepare_reasoning_data.py --datasets orca-math

# Phase 3: Fine-tune
python3 scripts/train_qlora.py \
    --model ./models/nano-giant-base \
    --data ./data/combined_reasoning.jsonl
```

## Step 3: Test the Model

```bash
# Quick test suite
python3 examples/quick_test.py --model ./models/nano-giant-trained

# Or interactive mode
python3 scripts/tree_of_thoughts.py --model ./models/nano-giant-trained
```

## Step 4: Use It!

### Interactive Mode

```bash
python3 scripts/tree_of_thoughts.py --model ./models/nano-giant-trained
```

Then type your questions!

### Programmatic Usage

```python
from scripts.tree_of_thoughts import TreeOfThoughts

# Load model
tot = TreeOfThoughts("./models/nano-giant-trained")

# Simple generation
answer = tot.simple_generate("What is 2+2?")

# Tree of Thoughts (better quality)
result = tot.think("Solve this math problem: ...", num_approaches=3)
print(result["solution"])
```

## Expected Timeline

- **Model Merge**: 10-30 minutes (downloads ~16GB model)
- **Data Prep**: 5-15 minutes (downloads dataset)
- **Training**: 2-8 hours (depends on hardware and dataset size)
- **Inference**: 5-10 seconds per question (with ToT)

## Troubleshooting

### "Out of Memory" Error

- Reduce batch size: `--batch-size 2`
- Use 4-bit quantization: `python3 scripts/quantize_model.py --model ./models/nano-giant-trained --output ./models/nano-giant-4bit --bits 4`
- Close other applications

### "Model Not Found" Error

- Check Hugging Face authentication: `huggingface-cli whoami`
- Ensure you have access to Llama 3.1 models
- Verify model path exists: `ls -la ./models/`

### Slow Training

- This is normal! Training takes hours on consumer hardware
- Monitor progress: Training logs will show loss decreasing
- You can stop and resume (checkpointing may be available)

## Next Steps

1. **Experiment**: Try different layer ranges in `merge_config.yml`
2. **Add Data**: Include more reasoning datasets
3. **Tune ToT**: Adjust number of approaches, critique depth
4. **Optimize**: Try different quantization levels

---

**Tip**: Start with the automated pipeline, then customize based on your needs!

