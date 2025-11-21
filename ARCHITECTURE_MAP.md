# Nano-Giant Model Architecture Map

## Overview

**Nano-Giant** is a depth-scaled language model built from Llama-3.1-8B-Instruct, fine-tuned for reasoning tasks, and enhanced with Tree of Thoughts inference.

```
Base Model (8B) → Depth Scaling → Fine-tuning → Quantization → Inference
```

---

## 1. Base Architecture: Llama-3.1-8B-Instruct

### Core Components
- **Model Type**: Transformer (Decoder-only)
- **Parameters**: 8.0B
- **Layers**: 32 transformer blocks
- **Hidden Size**: 4096
- **Attention Heads**: 32
- **Vocabulary Size**: 128,256 tokens
- **Context Length**: 8,192 tokens (configurable to 2048 for training)

### Layer Structure (Original)
```
Input Embedding
├── Layer 0-31: Transformer Blocks
│   ├── Attention (Self-Attention)
│   │   ├── Q, K, V projections
│   │   ├── Multi-head attention (32 heads)
│   │   └── Output projection
│   ├── Feed-Forward Network (FFN)
│   │   ├── Gate projection
│   │   ├── Up projection
│   │   └── Down projection
│   └── Layer Normalization (RMSNorm)
└── Output Layer (LM Head)
```

---

## 2. Depth Up-Scaling (SOLAR Method)

### Merge Strategy
**Method**: Passthrough merge with overlapping layers

### Layer Composition
```
Original Model: 32 layers (0-31)

Slice 1: Layers 0-24  (25 layers)
Slice 2: Layers 8-32  (25 layers, overlapping)

Merged Model: ~40 effective layers
```

### Architecture After Merge
```
Input Embedding
├── Layers 0-24 (from original)
│   └── [Standard Transformer Blocks]
├── Overlap Region: Layers 8-24 (duplicated)
│   └── [Creates depth scaling effect]
└── Layers 25-40 (from original layers 8-32)
    └── [Extended depth]
Output Layer (LM Head)
```

### Parameters
- **Original**: 8.0B parameters
- **After Merge**: ~12.0B parameters (50% increase)
- **Overlap**: Layers 8-24 are duplicated (17 layers)
- **Total Layers**: ~40 transformer blocks

### Configuration
```yaml
merge:
  first_slice: [0, 24]      # First 25 layers
  second_slice: [8, 32]      # Overlapping 25 layers
  dtype: "float16"
  merge_method: "passthrough"
```

---

## 3. Fine-Tuning Architecture (QLoRA)

### QLoRA Configuration
- **Method**: Quantized Low-Rank Adaptation
- **LoRA Layers**: 16 layers (applied to attention + FFN)
- **LoRA Rank**: 16
- **LoRA Alpha**: 32
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`

### Training Setup
```
Base Model: nano-giant-base (~12B)
├── Frozen Base Weights (FP16)
└── LoRA Adapters (Trainable)
    ├── Rank: 16
    ├── Alpha: 32
    └── Scaling: alpha/rank = 2.0
```

### LoRA Architecture
For each target module:
```
Original: W (4096 × 4096) = 16.7M parameters
LoRA:     W + ΔW
          ΔW = B × A
          A: (4096 × 16) = 65K parameters
          B: (16 × 4096) = 65K parameters
          Total LoRA: 130K parameters per module
```

### Training Hyperparameters
- **Batch Size**: 4
- **Learning Rate**: 0.0001
- **Epochs**: 3
- **Max Sequence Length**: 2048
- **Gradient Accumulation**: 1
- **Optimizer**: AdamW (via MLX-LM)

### Training Data
- **Format**: Chain-of-Thought reasoning
- **Datasets**: 
  - Microsoft Orca Math (200K examples)
  - OpenMathInstruct
- **Format**: `Question → Reasoning → Answer`

---

## 4. Quantization (Optional)

### 4-bit Quantization
- **Method**: GPTQ or AWQ (via MLX)
- **Bits**: 4-bit per weight
- **Activation**: FP16
- **Size Reduction**: ~75% (from ~24GB to ~6GB)

### Quantized Architecture
```
Quantized Model Structure:
├── Weights: 4-bit quantized
├── Scales: FP16 (per-group)
├── Zeros: FP16 (per-group)
└── Activations: FP16
```

---

## 5. Inference Architecture: Tree of Thoughts

### ToT Pipeline
```
Input Question
    ↓
┌─────────────────────────────────────┐
│ Step 1: Generate Approaches (×3)   │
│ Temperature: 0.7                   │
│ Max Tokens: 512 per approach       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Step 2: Critique Each Approach      │
│ Temperature: 0.3 (focused)          │
│ Evaluates: correctness, completeness│
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Step 3: Select Best Approach        │
│ Based on critique scores            │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Step 4: Generate Final Solution     │
│ Temperature: 0.5                    │
│ Using selected approach              │
└─────────────────────────────────────┘
    ↓
Final Answer
```

### ToT Configuration
```yaml
tot:
  num_approaches: 3
  max_tokens_per_step: 512
  temperature_approaches: 0.7
  temperature_critique: 0.3
  temperature_solution: 0.5
```

---

## 6. Complete Architecture Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT PROCESSING                          │
│  Tokenizer: SentencePiece (128K vocab)                       │
│  Embedding: 4096-dim → Layer 0                              │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              TRANSFORMER BLOCKS (40 layers)                  │
│                                                              │
│  Layer 0-7:   [Original early layers]                       │
│  Layer 8-24:  [Overlap region - duplicated]                 │
│  Layer 25-40: [Extended depth layers]                       │
│                                                              │
│  Each Block:                                                 │
│  ├── RMSNorm (Pre-Norm)                                      │
│  ├── Multi-Head Self-Attention (32 heads)                    │
│  │   └── LoRA adapters (if fine-tuned)                      │
│  ├── RMSNorm                                                │
│  └── Feed-Forward Network (SwiGLU)                          │
│      └── LoRA adapters (if fine-tuned)                       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                    OUTPUT PROCESSING                         │
│  Final RMSNorm                                               │
│  LM Head: 4096 → 128,256 (vocab size)                       │
│  Logits → Softmax → Token Probabilities                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              TREE OF THOUGHTS (Inference)                    │
│  Multi-step reasoning with approach generation              │
│  and critique                                                │
└─────────────────────────────────────────────────────────────┘
```

---

## 7. Memory Architecture (Apple Silicon)

### Unified Memory Usage
- **Platform**: Apple Silicon (M1/M2/M3)
- **Memory Type**: Unified Memory Architecture
- **Optimization**: MLX framework (Metal backend)
- **Memory Sharing**: CPU/GPU share same memory pool

### Model Sizes
```
Base Model (FP16):        ~24 GB
Fine-tuned (FP16):       ~24 GB
Quantized (4-bit):       ~6 GB
LoRA Adapters:           ~50 MB
```

---

## 8. Key Architectural Innovations

### 1. Depth Up-Scaling
- **Innovation**: Duplicate middle layers instead of training from scratch
- **Benefit**: 50% parameter increase with minimal training
- **Method**: SOLAR 10.7B technique

### 2. Overlapping Layers
- **Innovation**: Layers 8-24 appear twice
- **Benefit**: Creates deeper reasoning pathways
- **Effect**: Model can "rethink" through overlap region

### 3. QLoRA Fine-tuning
- **Innovation**: Train only low-rank adapters
- **Benefit**: Efficient fine-tuning on reasoning data
- **Memory**: ~50MB trainable parameters vs 12B full model

### 4. Tree of Thoughts
- **Innovation**: Multi-step reasoning at inference
- **Benefit**: Simulates "System 2" thinking
- **Trade-off**: Slower inference, higher quality

---

## 9. Model Specifications Summary

| Component | Specification |
|-----------|--------------|
| **Base Model** | Llama-3.1-8B-Instruct |
| **Merged Layers** | ~40 transformer blocks |
| **Parameters** | ~12.0B (merged) |
| **Hidden Size** | 4096 |
| **Attention Heads** | 32 |
| **Vocabulary** | 128,256 tokens |
| **Context Length** | 2048 (training), 8192 (inference) |
| **Precision** | FP16 (base), 4-bit (quantized) |
| **LoRA Rank** | 16 |
| **LoRA Alpha** | 32 |
| **LoRA Layers** | 16 |
| **Framework** | MLX (Apple Silicon) |

---

## 10. Data Flow Example

### Training Flow
```
Reasoning Dataset (JSONL)
    ↓
Format: "Question → Reasoning → Answer"
    ↓
Tokenize (max_length: 2048)
    ↓
Forward Pass (12B model + LoRA)
    ↓
Loss Calculation (Cross-Entropy)
    ↓
Backward Pass (LoRA gradients only)
    ↓
Update LoRA Adapters
```

### Inference Flow
```
User Question
    ↓
Tokenize
    ↓
Generate 3 Approaches (ToT Step 1)
    ↓
Critique Each Approach (ToT Step 2)
    ↓
Select Best Approach (ToT Step 3)
    ↓
Generate Final Answer (ToT Step 4)
    ↓
Return Answer
```

---

## 11. File Structure Reference

```
models/
├── nano-giant-base/          # Merged model (~12B, FP16)
│   ├── config.json
│   ├── tokenizer.json
│   └── model.safetensors
│
├── nano-giant-trained/       # Fine-tuned model
│   ├── adapter_config.json   # LoRA config
│   ├── adapter_model.safetensors  # LoRA weights
│   └── [base model reference]
│
└── nano-giant-4bit/          # Quantized model (optional)
    ├── config.json
    └── model.safetensors
```

---

## 12. Performance Characteristics

### Computational Complexity
- **Attention**: O(n²) where n = sequence length
- **FFN**: O(n × d²) where d = hidden size
- **Total**: O(n² + n × d²) per layer
- **40 Layers**: ~40× base complexity

### Memory Complexity
- **Activation Memory**: O(n × d × layers)
- **Weight Memory**: O(d² × layers)
- **Gradient Memory**: O(d² × lora_layers) (QLoRA)

### Inference Speed
- **Base Model**: ~10-20 tokens/sec (M2/M3)
- **With ToT**: ~3-5 tokens/sec (3× approaches + critique)
- **Quantized**: ~2× faster

---

This architecture map provides a complete overview of the Nano-Giant model structure, from base model through depth scaling, fine-tuning, and inference.

