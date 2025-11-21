#!/usr/bin/env python3
"""
Tree of Thoughts (ToT) Inference Engine
Implements "System 2" thinking for the Nano-Giant model.
This is the breakthrough that makes a small model rival GPT-4.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load, generate
import json
from typing import List, Dict, Tuple
import time

class TreeOfThoughts:
    """
    Tree of Thoughts reasoning engine.
    Instead of generating one answer, it:
    1. Generates multiple approaches
    2. Critiques each approach
    3. Selects the best one
    4. Solves using the selected approach
    """
    
    def __init__(self, model_path: str, tokenizer_path: str = None):
        """
        Initialize ToT engine with model.
        
        Args:
            model_path: Path to fine-tuned model
            tokenizer_path: Optional path to tokenizer (if different from model)
        """
        print(f"🧠 Loading Nano-Giant model from {model_path}...")
        self.model, self.tokenizer = load(model_path, tokenizer_path=tokenizer_path)
        print("✅ Model loaded!")
    
    def generate_approaches(self, question: str, num_approaches: int = 3) -> List[str]:
        """
        Generate multiple possible approaches to solve the problem.
        """
        prompt = f"""Question: {question}

Generate {num_approaches} different approaches to solve this problem. Think creatively and consider multiple angles.

Approach 1:"""
        
        # Generate approaches
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=512,
            temp=0.7,  # Higher temperature for creativity
        )
        
        # Parse approaches
        approaches = []
        lines = response.split("\n")
        current_approach = ""
        
        for line in lines:
            if line.startswith("Approach"):
                if current_approach:
                    approaches.append(current_approach.strip())
                current_approach = line
            else:
                current_approach += "\n" + line
        
        if current_approach:
            approaches.append(current_approach.strip())
        
        # Ensure we have enough approaches
        while len(approaches) < num_approaches:
            # Generate more if needed
            additional = generate(
                self.model,
                self.tokenizer,
                prompt=f"{prompt}\n\nApproach {len(approaches) + 1}:",
                max_tokens=256,
                temp=0.7,
            )
            approaches.append(additional.strip())
        
        return approaches[:num_approaches]
    
    def critique_approach(self, question: str, approach: str) -> Dict[str, any]:
        """
        Critique an approach for strengths and weaknesses.
        """
        prompt = f"""Question: {question}

Approach: {approach}

Critically evaluate this approach. Identify:
1. Strengths: What makes this approach good?
2. Weaknesses: What are potential flaws or limitations?
3. Feasibility: How practical is this approach?
4. Score: Rate this approach from 1-10.

Evaluation:"""
        
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=256,
            temp=0.3,  # Lower temperature for more focused critique
        )
        
        # Extract score if present
        score = 5  # Default
        if "Score:" in response or "score:" in response:
            import re
            score_match = re.search(r'[Ss]core[:\s]+(\d+)', response)
            if score_match:
                score = int(score_match.group(1))
        
        return {
            "approach": approach,
            "critique": response,
            "score": score,
        }
    
    def select_best_approach(self, critiques: List[Dict]) -> Dict:
        """
        Select the best approach based on critiques.
        """
        # Sort by score
        sorted_critiques = sorted(critiques, key=lambda x: x["score"], reverse=True)
        return sorted_critiques[0]
    
    def solve_with_approach(self, question: str, approach: str) -> str:
        """
        Solve the problem using the selected approach.
        """
        prompt = f"""Question: {question}

Selected Approach: {approach}

Now solve the problem step by step using this approach. Show your reasoning clearly.

Solution:"""
        
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=1024,
            temp=0.5,  # Balanced temperature for reasoning
        )
        
        return response
    
    def think(self, question: str, num_approaches: int = 3) -> Dict[str, any]:
        """
        Complete Tree of Thoughts reasoning process.
        This is the "System 2" thinking that makes small models competitive.
        """
        print(f"\n🤔 Thinking about: {question}\n")
        start_time = time.time()
        
        # Step 1: Generate approaches
        print("📋 Step 1: Generating multiple approaches...")
        approaches = self.generate_approaches(question, num_approaches)
        print(f"✅ Generated {len(approaches)} approaches\n")
        
        # Step 2: Critique each approach
        print("🔍 Step 2: Critiquing each approach...")
        critiques = []
        for i, approach in enumerate(approaches, 1):
            print(f"   Evaluating approach {i}...")
            critique = self.critique_approach(question, approach)
            critiques.append(critique)
            print(f"   Score: {critique['score']}/10")
        print()
        
        # Step 3: Select best approach
        print("⭐ Step 3: Selecting best approach...")
        best = self.select_best_approach(critiques)
        print(f"✅ Selected approach with score {best['score']}/10\n")
        
        # Step 4: Solve using best approach
        print("💡 Step 4: Solving with selected approach...")
        solution = self.solve_with_approach(question, best["approach"])
        print("✅ Solution generated\n")
        
        elapsed = time.time() - start_time
        
        return {
            "question": question,
            "approaches": approaches,
            "critiques": critiques,
            "selected_approach": best["approach"],
            "solution": solution,
            "thinking_time": elapsed,
        }
    
    def simple_generate(self, prompt: str, max_tokens: int = 512, temp: float = 0.7) -> str:
        """
        Simple generation without ToT (for comparison).
        """
        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temp,
        )


def main():
    """
    Interactive Tree of Thoughts interface.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Tree of Thoughts inference")
    parser.add_argument(
        "--model",
        type=str,
        default="./models/nano-giant-trained",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to answer (if not provided, enters interactive mode)"
    )
    parser.add_argument(
        "--approaches",
        type=int,
        default=3,
        help="Number of approaches to generate"
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simple generation instead of ToT"
    )
    
    args = parser.parse_args()
    
    # Initialize ToT engine
    tot = TreeOfThoughts(args.model)
    
    if args.question:
        # Single question mode
        if args.simple:
            print("📝 Simple generation mode:")
            response = tot.simple_generate(args.question)
            print(f"\n{response}\n")
        else:
            result = tot.think(args.question, args.approaches)
            print("=" * 80)
            print("FINAL SOLUTION:")
            print("=" * 80)
            print(result["solution"])
            print("\n" + "=" * 80)
            print(f"Thinking time: {result['thinking_time']:.2f} seconds")
    else:
        # Interactive mode
        print("\n🧠 Nano-Giant Tree of Thoughts Engine")
        print("Type 'exit' to quit, 'simple' to toggle simple mode\n")
        
        simple_mode = False
        
        while True:
            question = input("Question: ").strip()
            
            if question.lower() == "exit":
                break
            elif question.lower() == "simple":
                simple_mode = not simple_mode
                print(f"Simple mode: {'ON' if simple_mode else 'OFF'}\n")
                continue
            elif not question:
                continue
            
            if simple_mode:
                response = tot.simple_generate(question)
                print(f"\n{response}\n")
            else:
                result = tot.think(question, args.approaches)
                print("=" * 80)
                print("FINAL SOLUTION:")
                print("=" * 80)
                print(result["solution"])
                print("\n" + "=" * 80)
                print(f"Thinking time: {result['thinking_time']:.2f} seconds\n")


if __name__ == "__main__":
    main()

