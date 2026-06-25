"""Evaluation script for nano-rlvr models.

Usage: python eval.py --checkpoint checkpoints/reinforce --task arithmetic
"""

import argparse
import json
import os

import torch
from tqdm import tqdm

from nano_rlvr.model import generate_completions, load_model
from nano_rlvr.utils import get_task, score_completions, set_seed


def evaluate(checkpoint_path, task_name, num_problems=4, batch_size=8, seed=42):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {checkpoint_path} on {device}...")
    model, tokenizer = load_model(checkpoint_path, device)
    model.eval()

    generate_fn = get_task(task_name)
    problems = generate_fn(num_problems)
    prompts = [p for p, _ in problems]
    answers = [a for _, a in problems]

    all_rewards = []
    
    print(f"Evaluating on {num_problems} {task_name} problems...")
    for i in tqdm(range(0, num_problems, batch_size)):
        batch_prompts = prompts[i:i+batch_size]
        batch_answers = answers[i:i+batch_size]
        
        gen = generate_completions(
            model,
            tokenizer,
            batch_prompts,
            max_new_tokens=256,
            temperature=0.0,  # Greedy decoding for eval
            num_samples=1,
        )
        
        rewards = score_completions(gen["completions"], batch_prompts, batch_answers, task_name)
        all_rewards.extend(rewards)

    accuracy = sum(all_rewards) / len(all_rewards)
    print(f"\nAccuracy ({task_name}): {accuracy:.2%} ({sum(all_rewards)}/{len(all_rewards)})")
    
    # Save results
    results_file = "eval_results.json"
    results = {}
    if os.path.exists(results_file):
        with open(results_file, "r") as f:
            results = json.load(f)
            
    if checkpoint_path not in results:
        results[checkpoint_path] = {}
        
    results[checkpoint_path][task_name] = accuracy
    
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"Results saved to {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="Qwen/Qwen3-0.6B-Base",
                        help="Path to checkpoint directory or HF model name")
    parser.add_argument("--task", type=str, default="arithmetic", choices=["arithmetic", "countdown"])
    parser.add_argument("--num_problems", type=int, default=4)
    args = parser.parse_args()
    
    evaluate(args.checkpoint, args.task, args.num_problems)
