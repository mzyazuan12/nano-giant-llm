#!/usr/bin/env python3
"""
QLoRA Fine-tuning Script for Nano-Giant
Uses MLX-LM to fine-tune the depth-scaled model on reasoning data.
This "heals" the layer seam and teaches the model to reason.
"""

import os
import sys
import json
from pathlib import Path
import subprocess

def train_qlora(
    model_path: str,
    data_path: str,
    output_path: str = "./models/nano-giant-trained",
    lora_layers: int = 16,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    num_epochs: int = 3,
    max_seq_length: int = 2048,
):
    """
    Fine-tune model using QLoRA (Quantized Low-Rank Adaptation).
    
    Args:
        model_path: Path to merged base model
        data_path: Path to JSONL training data
        output_path: Where to save fine-tuned model
        lora_layers: Number of layers to apply LoRA to
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
        max_seq_length: Maximum sequence length
    """
    print("🧠 Starting QLoRA fine-tuning on reasoning data...")
    print(f"📦 Model: {model_path}")
    print(f"📚 Data: {data_path}")
    print(f"💾 Output: {output_path}")
    
    # Ensure paths exist
    if not Path(model_path).exists():
        print(f"❌ Model path does not exist: {model_path}")
        sys.exit(1)
    
    if not Path(data_path).exists():
        print(f"❌ Data path does not exist: {data_path}")
        sys.exit(1)
    
    # Convert JSONL to MLX format if needed
    # MLX-LM expects specific format, so we'll use the built-in trainer
    print("🔧 Converting data format for MLX...")
    
    # Convert data to MLX format (JSONL with "text" field)
    print("📝 Converting data to MLX format...")
    mlx_data_path = "/tmp/mlx_train_data.jsonl"
    formatted_count = 0
    
    with open(data_path, "r") as f_in, open(mlx_data_path, "w") as f_out:
        for line in f_in:
            item = json.loads(line)
            # MLX-LM expects "text" field
            text = item.get("text", "")
            if not text and "instruction" in item:
                # Format as instruction-following if needed
                instruction = item.get("instruction", "")
                output = item.get("output", "")
                text = f"{instruction}\n\n{output}"
            
            if text:
                f_out.write(json.dumps({"text": text}) + "\n")
                formatted_count += 1
    
    print(f"✅ Formatted {formatted_count} examples")
    
    # Use MLX-LM command-line interface for training
    # mlx_lm.lora is the CLI command for LoRA training
    cmd = [
        "python", "-m", "mlx_lm.lora",
        "--model", model_path,
        "--data", mlx_data_path,
        "--adapter-path", output_path,
        "--batch-size", str(batch_size),
        "--lora-layers", str(lora_layers),
        "--learning-rate", str(learning_rate),
        "--num-epochs", str(num_epochs),
        "--max-seq-length", str(max_seq_length),
    ]
    
    print("🚀 Running MLX-LM LoRA training...")
    print(f"🔧 Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    if result.returncode == 0:
        print(f"✅ Model fine-tuned successfully!")
        print(f"💾 Saved to: {output_path}")
        return output_path
    else:
        print(f"❌ Training failed")
        sys.exit(1)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune model with QLoRA")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to merged base model"
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to JSONL training data"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./models/nano-giant-trained",
        help="Output directory for fine-tuned model"
    )
    parser.add_argument(
        "--lora-layers",
        type=int,
        default=16,
        help="Number of LoRA layers"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    
    args = parser.parse_args()
    
    train_qlora(
        model_path=args.model,
        data_path=args.data,
        output_path=args.output,
        lora_layers=args.lora_layers,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
    )

