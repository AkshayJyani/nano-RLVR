"""Plotting script for nano-rlvr training curves and evaluation results.

Usage: python plot.py
"""

import json
import os
import csv

import matplotlib.pyplot as plt
import numpy as np


def smooth(scalars, weight=0.9):
    """Exponential moving average smoothing."""
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def load_csv(filename):
    steps = []
    rewards = []
    if not os.path.exists(filename):
        return steps, rewards
        
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            rewards.append(float(row["reward"]))
    return steps, rewards


def plot_training_curves():
    os.makedirs("plots", exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    logs = {
        "REINFORCE": "logs/reinforce.csv",
        "GRPO": "logs/grpo.csv",
        "DPO": "logs/dpo.csv"
    }
    
    for name, path in logs.items():
        steps, rewards = load_csv(path)
        if steps:
            # Plot raw rewards with low alpha
            plt.plot(steps, rewards, alpha=0.3, label=f"{name} (raw)")
            # Plot smoothed rewards
            smoothed_rewards = smooth(rewards, weight=0.8)
            plt.plot(steps, smoothed_rewards, linewidth=2, label=f"{name} (smoothed)")
            
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Mean Reward", fontsize=12)
    plt.title("RLVR Training Curves (Qwen3-0.6B-Base)", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    out_path = "plots/training_curves.png"
    plt.savefig(out_path, dpi=300)
    print(f"Saved {out_path}")
    plt.close()


def plot_eval_comparison():
    results_file = "eval_results.json"
    if not os.path.exists(results_file):
        print(f"No {results_file} found. Run eval.py first to generate evaluation plots.")
        return
        
    with open(results_file, "r") as f:
        results = json.load(f)
        
    methods = ["Qwen/Qwen3-0.6B-Base", "checkpoints/reinforce", "checkpoints/grpo", "checkpoints/dpo"]
    display_names = ["Base", "REINFORCE", "GRPO", "DPO"]
    tasks = ["arithmetic", "countdown"]
    
    # Extract data for plotting
    data = {task: [] for task in tasks}
    for method in methods:
        for task in tasks:
            val = results.get(method, {}).get(task, 0.0)
            data[task].append(val)
            
    x = np.arange(len(methods))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    
    # Plot arithmetic bars
    bars1 = plt.bar(x - width/2, data["arithmetic"], width, label='Arithmetic')
    # Plot countdown bars
    bars2 = plt.bar(x + width/2, data["countdown"], width, label='Countdown')
    
    plt.xlabel("Model / Method", fontsize=12)
    plt.ylabel("Accuracy (Reward Rate)", fontsize=12)
    plt.title("Final Evaluation Accuracy by Task", fontsize=14)
    plt.xticks(x, display_names)
    plt.legend()
    plt.grid(True, axis='y', linestyle="--", alpha=0.7)
    plt.ylim(0, 1.05)
    
    # Add value labels on top of bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                         f'{height:.1%}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    out_path = "plots/eval_comparison.png"
    plt.savefig(out_path, dpi=300)
    print(f"Saved {out_path}")
    plt.close()


if __name__ == "__main__":
    try:
        import matplotlib
    except ImportError:
        print("Please install matplotlib: pip install matplotlib")
        exit(1)
        
    plot_training_curves()
    plot_eval_comparison()
