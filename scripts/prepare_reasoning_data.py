#!/usr/bin/env python3
"""
Prepare Reasoning Dataset for Fine-tuning
Downloads and formats reasoning datasets (CoT, math, logic) for training.
"""

import json
import os
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

def format_cot_example(example):
    """
    Format example into Chain-of-Thought format.
    Ensures model always outputs reasoning before answer.
    """
    if "question" in example and "answer" in example:
        question = example["question"]
        answer = example.get("answer", "")
        reasoning = example.get("reasoning", example.get("chain_of_thought", ""))
        
        # Format: Question -> Reasoning -> Answer
        if reasoning:
            formatted = f"Question: {question}\n\nLet me think step by step:\n{reasoning}\n\nTherefore, the answer is: {answer}"
        else:
            formatted = f"Question: {question}\n\nLet me think step by step:\n[Reasoning process]\n\nTherefore, the answer is: {answer}"
        
        return {
            "text": formatted,
            "instruction": question,
            "output": f"Let me think step by step:\n{reasoning}\n\nTherefore, the answer is: {answer}" if reasoning else answer
        }
    
    return None

def prepare_orca_math(output_path: str = "./data/reasoning_data.jsonl"):
    """
    Prepare Microsoft Orca Math dataset.
    """
    print("📥 Downloading Orca Math dataset...")
    dataset = load_dataset("microsoft/orca-math-word-problems-200k", split="train")
    
    print(f"📊 Processing {len(dataset)} examples...")
    formatted_data = []
    
    for example in tqdm(dataset):
        formatted = format_cot_example(example)
        if formatted:
            formatted_data.append(formatted)
    
    # Save as JSONL
    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        for item in formatted_data:
            f.write(json.dumps(item) + "\n")
    
    print(f"✅ Saved {len(formatted_data)} examples to {output_path}")
    return output_path

def prepare_openmath(output_path: str = "./data/openmath_data.jsonl"):
    """
    Prepare OpenMathInstruct dataset.
    """
    print("📥 Downloading OpenMathInstruct dataset...")
    try:
        dataset = load_dataset("openmathinstruct/openmathinstruct", split="train")
        
        print(f"📊 Processing {len(dataset)} examples...")
        formatted_data = []
        
        for example in tqdm(dataset):
            # OpenMathInstruct already has reasoning traces
            if "question" in example or "problem" in example:
                formatted = format_cot_example(example)
                if formatted:
                    formatted_data.append(formatted)
        
        os.makedirs(Path(output_path).parent, exist_ok=True)
        with open(output_path, "w") as f:
            for item in formatted_data:
                f.write(json.dumps(item) + "\n")
        
        print(f"✅ Saved {len(formatted_data)} examples to {output_path}")
        return output_path
    except Exception as e:
        print(f"⚠️  Could not load OpenMathInstruct: {e}")
        return None

def combine_datasets(data_paths: list, output_path: str = "./data/combined_reasoning.jsonl"):
    """
    Combine multiple reasoning datasets.
    """
    print("🔗 Combining datasets...")
    combined = []
    
    for path in data_paths:
        if Path(path).exists():
            with open(path, "r") as f:
                for line in f:
                    combined.append(json.loads(line))
    
    # Shuffle
    import random
    random.shuffle(combined)
    
    # Save combined
    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        for item in combined:
            f.write(json.dumps(item) + "\n")
    
    print(f"✅ Combined {len(combined)} examples to {output_path}")
    return output_path

if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Prepare reasoning datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["orca-math", "openmath", "all"],
        default=["orca-math"],
        help="Datasets to prepare"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./data/combined_reasoning.jsonl",
        help="Output path for combined dataset"
    )
    
    args = parser.parse_args()
    
    data_paths = []
    
    if "all" in args.datasets or "orca-math" in args.datasets:
        orca_path = prepare_orca_math()
        data_paths.append(orca_path)
    
    if "all" in args.datasets or "openmath" in args.datasets:
        openmath_path = prepare_openmath()
        if openmath_path:
            data_paths.append(openmath_path)
    
    if len(data_paths) > 1:
        combine_datasets(data_paths, args.output)
    elif len(data_paths) == 1:
        print(f"✅ Using single dataset: {data_paths[0]}")

