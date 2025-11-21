#!/usr/bin/env python3
"""
Model Quantization Script
Converts model to 4-bit or lower precision for efficient inference.
"""

import argparse
from mlx_lm import load, quantize
from pathlib import Path

def quantize_model(
    model_path: str,
    output_path: str,
    bits: int = 4,
):
    """
    Quantize model to specified bit precision.
    
    Args:
        model_path: Path to model to quantize
        output_path: Where to save quantized model
        bits: Quantization bits (4 or 8)
    """
    print(f"🔧 Quantizing model to {bits}-bit...")
    print(f"📦 Input: {model_path}")
    print(f"💾 Output: {output_path}")
    
    # Load model
    print("Loading model...")
    model, tokenizer = load(model_path)
    
    # Quantize
    print(f"Quantizing to {bits}-bit...")
    quantize(
        model=model,
        tokenizer=tokenizer,
        bits=bits,
        output_path=output_path,
    )
    
    print(f"✅ Model quantized and saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to model to quantize"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for quantized model"
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="Quantization bits"
    )
    
    args = parser.parse_args()
    quantize_model(args.model, args.output, args.bits)

