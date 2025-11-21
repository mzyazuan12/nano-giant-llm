# Project Structure

```
llm/
├── README.md                      # Main documentation
├── QUICKSTART.md                  # Quick start guide
├── PROJECT_STRUCTURE.md           # This file
├── requirements.txt               # Python dependencies
├── config.yaml                    # Configuration file
├── merge_config.yml               # MergeKit configuration for depth up-scaling
├── .gitignore                     # Git ignore rules
│
├── scripts/                       # Core scripts
│   ├── __init__.py
│   ├── merge_model.py            # Phase 1: Depth up-scaling merge
│   ├── prepare_reasoning_data.py # Phase 2: Dataset preparation
│   ├── train_qlora.py            # Phase 3: QLoRA fine-tuning
│   ├── tree_of_thoughts.py      # Inference engine (System 2 thinking)
│   ├── quantize_model.py         # Model quantization
│   └── build_pipeline.sh         # Automated build pipeline
│
├── examples/                      # Example scripts
│   └── quick_test.py             # Test suite for model
│
├── models/                        # Model checkpoints (created during build)
│   ├── nano-giant-base/          # Merged base model (~12B params)
│   ├── nano-giant-trained/       # Fine-tuned model
│   └── nano-giant-4bit/          # Quantized model (optional)
│
└── data/                          # Training data (created during build)
    └── combined_reasoning.jsonl  # Formatted reasoning dataset
```

## Workflow

1. **Setup** → Install dependencies, authenticate with Hugging Face
2. **Merge** → Create depth-scaled model from Llama 3.1-8B
3. **Prepare** → Download and format reasoning datasets
4. **Train** → Fine-tune with QLoRA on reasoning data
5. **Infer** → Use Tree of Thoughts for high-quality reasoning

## Key Files

- `merge_config.yml`: Defines how to stack layers (SOLAR 10.7B method)
- `tree_of_thoughts.py`: The breakthrough - implements recursive reasoning
- `config.yaml`: Centralized configuration for all components
- `build_pipeline.sh`: One-command build automation

