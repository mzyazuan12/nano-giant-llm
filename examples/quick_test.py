#!/usr/bin/env python3
"""
Quick test script for Nano-Giant model
Tests both simple generation and Tree of Thoughts.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.tree_of_thoughts import TreeOfThoughts

def test_simple_generation(model_path: str):
    """Test simple generation (baseline)."""
    print("=" * 80)
    print("TEST 1: Simple Generation (Baseline)")
    print("=" * 80)
    
    tot = TreeOfThoughts(model_path)
    
    question = "If a train travels 120 miles in 2 hours, what is its average speed?"
    
    print(f"\nQuestion: {question}\n")
    response = tot.simple_generate(question, max_tokens=256)
    print(f"Answer: {response}\n")

def test_tree_of_thoughts(model_path: str):
    """Test Tree of Thoughts reasoning."""
    print("=" * 80)
    print("TEST 2: Tree of Thoughts (System 2 Thinking)")
    print("=" * 80)
    
    tot = TreeOfThoughts(model_path)
    
    question = "A store sells apples for $2 per pound and oranges for $3 per pound. " \
               "If you buy 5 pounds of apples and 3 pounds of oranges, how much do you spend in total?"
    
    result = tot.think(question, num_approaches=3)
    
    print("\n" + "=" * 80)
    print("FINAL SOLUTION:")
    print("=" * 80)
    print(result["solution"])
    print("\n" + "=" * 80)
    print(f"Thinking time: {result['thinking_time']:.2f} seconds")
    print(f"Selected approach score: {result['selected_approach']['score']}/10")
    print("=" * 80)

def test_complex_reasoning(model_path: str):
    """Test on a more complex reasoning problem."""
    print("\n" + "=" * 80)
    print("TEST 3: Complex Reasoning Problem")
    print("=" * 80)
    
    tot = TreeOfThoughts(model_path)
    
    question = "You have 12 coins, one of which is counterfeit and weighs slightly less. " \
               "You have a balance scale. How can you find the counterfeit coin in just 3 weighings?"
    
    result = tot.think(question, num_approaches=3)
    
    print("\n" + "=" * 80)
    print("FINAL SOLUTION:")
    print("=" * 80)
    print(result["solution"])
    print("\n" + "=" * 80)
    print(f"Thinking time: {result['thinking_time']:.2f} seconds")
    print("=" * 80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Quick test of Nano-Giant model")
    parser.add_argument(
        "--model",
        type=str,
        default="./models/nano-giant-trained",
        help="Path to trained model"
    )
    parser.add_argument(
        "--test",
        choices=["simple", "tot", "complex", "all"],
        default="all",
        help="Which test to run"
    )
    
    args = parser.parse_args()
    
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first or specify the correct path.")
        sys.exit(1)
    
    print("🧪 Nano-Giant Model Test Suite")
    print(f"📦 Model: {model_path}\n")
    
    if args.test in ["simple", "all"]:
        test_simple_generation(str(model_path))
    
    if args.test in ["tot", "all"]:
        test_tree_of_thoughts(str(model_path))
    
    if args.test in ["complex", "all"]:
        test_complex_reasoning(str(model_path))
    
    print("\n✅ All tests complete!")

