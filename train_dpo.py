"""Direct Preference Optimization (DPO) with Verifiable Rewards.

Usage: python train_dpo.py
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nano_rlvr.model import generate_completions, load_model, get_per_token_logps
from nano_rlvr.utils import (
    construct_dpo_pairs,
    forward_logps,
    get_task,
    make_ref_model,
    score_completions,
    set_seed,
    setup_logging,
    csv_logger,
)


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-0.6B-Base"
    device: str = "cuda"
    task: str = "arithmetic"
    lr: float = 1e-6
    batch_size: int = 4
    group_size: int = 8
    max_steps: int = 5
    max_new_tokens: int = 256
    temperature: float = 0.7
    beta: float = 0.1
    seed: int = 42
    use_wandb: bool = False
    log_interval: int = 1
    sample_interval: int = 10
    save_dir: str = "checkpoints/dpo"


def train(cfg: Config):
    set_seed(cfg.seed)
    if not torch.cuda.is_available() and cfg.device == "cuda":
        print("CUDA not available, falling back to CPU")
        cfg.device = "cpu"

    log = setup_logging(use_wandb=cfg.use_wandb, run_name="dpo")
    csv_log = csv_logger("logs/dpo.csv")
    print(f"Loading model {cfg.model_name}...")
    model, tokenizer = load_model(cfg.model_name, cfg.device)
    ref_model = make_ref_model(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    generate_fn = get_task(cfg.task)

    for step in range(1, cfg.max_steps + 1):
        model.train()

        problems = generate_fn(cfg.batch_size)
        prompts = [p for p, _ in problems]
        answers = [a for _, a in problems]

        gen = generate_completions(
            model,
            tokenizer,
            prompts,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            num_samples=cfg.group_size,
        )

        rewards = score_completions(
            gen["completions"],
            prompts,
            answers,
            cfg.task,
            group_size=cfg.group_size,
        )
        rewards_t = torch.tensor(rewards, device=cfg.device)
        mean_reward = rewards_t.mean().item()

        pairs = construct_dpo_pairs(rewards, cfg.group_size)
        
        if not pairs:
            # If no pairs could be constructed (all right or all wrong), skip update
            if step % cfg.log_interval == 0:
                log({"reward": mean_reward, "loss": 0.0, "pairs": 0}, step)
            continue

        full_ids, full_mask = gen["full_ids"], gen["full_mask"]
        prompt_len = gen["prompt_ids"].shape[1]
        comp_mask = gen["completion_mask"]
        
        # Get reference log probs
        ref_logps = get_per_token_logps(ref_model, full_ids, full_mask)
        comp_len = min(ref_logps.shape[1] - prompt_len + 1, comp_mask.shape[1])
        ref_comp_logps = ref_logps[:, prompt_len - 1 :][:, :comp_len]
        
        # Get current log probs
        curr_logps = forward_logps(model, full_ids, full_mask, prompt_len, comp_len)
        comp_mask = comp_mask[:, :comp_len]
        
        # Compute log(pi_theta / pi_ref) per sequence
        curr_seq_logps = (curr_logps * comp_mask).sum(dim=1)
        ref_seq_logps = (ref_comp_logps * comp_mask).sum(dim=1)
        
        log_ratios = curr_seq_logps - ref_seq_logps

        losses = []
        for chosen_idx, rejected_idx in pairs:
            log_ratio_chosen = log_ratios[chosen_idx]
            log_ratio_rejected = log_ratios[rejected_idx]
            
            # DPO loss: -log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))
            pair_loss = -F.logsigmoid(cfg.beta * (log_ratio_chosen - log_ratio_rejected))
            losses.append(pair_loss)

        loss = torch.stack(losses).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % cfg.log_interval == 0:
            log(
                {
                    "reward": mean_reward,
                    "loss": loss.item(),
                    "pairs": len(pairs),
                },
                step,
            )
            csv_log(
                {
                    "reward": mean_reward,
                    "loss": loss.item(),
                    "pairs": len(pairs),
                },
                step,
            )

        if step % cfg.sample_interval == 0:
            print(f"\n--- Sample (step {step}) ---")
            print(f"Prompt: {prompts[0].strip()}")
            chosen_idx, rejected_idx = pairs[0] if pairs else (0, 0)
            if pairs:
                print(f"Chosen (reward={rewards[chosen_idx]}):")
                print(f"  {gen['completions'][chosen_idx].strip()}")
                print(f"Rejected (reward={rewards[rejected_idx]}):")
                print(f"  {gen['completions'][rejected_idx].strip()}")
            print(f"Expected: {answers[0]}")
            print(f"Group rewards: {rewards[: cfg.group_size]}")
            print("---\n")

    print("Training complete.")
    print(f"Saving model to {cfg.save_dir}...")
    model.save_pretrained(cfg.save_dir)
    tokenizer.save_pretrained(cfg.save_dir)


if __name__ == "__main__":
    train(Config())
