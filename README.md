# nano-rlvr

Minimal implementation of Reinforcement Learning with Verifiable Rewards (RLVR) — used e.g in [DeepSeek-R1](https://arxiv.org/abs/2501.12948). nanoGPT-style: single GPU, minimal infra, and readable top-to-bottom.


## Algorithms

### REINFORCE (`train_reinforce.py`)

Simplest policy gradient. For each prompt:

1. Generate a completion
2. Check the answer (reward = 0 or 1)
3. `loss = -(reward - baseline) * log_prob(completion)`
4. KL penalty against a frozen reference model to prevent collapse

Baseline is a running mean of rewards.

### GRPO (`train_grpo.py`)

Group Relative Policy Optimization — the DeepSeek-R1 algorithm. For each prompt, generate K completions and compute advantages relative to the group:

```
advantage_i = (reward_i - mean(group_rewards)) / std(group_rewards)
```

No critic network needed. Then PPO-style clipped optimization:

```
ratio = pi(a|s) / pi_old(a|s)
loss = -min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv)
```

Multiple epochs per batch, plus KL penalty.

### DPO (`train_dpo.py`)

Direct Preference Optimization — offline preference learning from verifiable rewards.
For each prompt, generate K completions, then construct preference pairs from 
correct (chosen) vs incorrect (rejected) completions:

loss = -log σ(β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x)))

No advantage estimation or clipping needed.

## Quickstart

```bash
uv sync
python train_reinforce.py
python train_grpo.py
python train_dpo.py
```

Dev extras (wandb, ruff, pre-commit): `uv sync --all-extras`

All scripts fall back to CPU if CUDA isn't available.

## Evaluation & Plotting

Evaluate a saved checkpoint on a held-out set:

```bash
python eval.py --checkpoint checkpoints/reinforce --task arithmetic
python eval.py --checkpoint checkpoints/grpo --task countdown
```

Plot training curves and compare final evaluation accuracy:

```bash
python plot.py
```

## What to expect

Reward should climb over ~100-200 steps. Sample completions are printed periodically — you can watch the model start producing step-by-step reasoning. Arithmetic converges faster; countdown is harder.

## Structure

```
src/nano_rlvr/
  model.py      Model loading, batched generation with log-probs
  rewards.py    Verifiable reward functions (arithmetic, countdown)
  data.py       Online problem generators
  utils.py      KL divergence, advantage normalization, logging

train_reinforce.py   REINFORCE + verifiable rewards
train_grpo.py        GRPO (DeepSeek-R1 algorithm)
train_dpo.py         DPO from verifiable reward pairs
eval.py              Evaluation script
plot.py              Plotting script
```

The "nano" is about the RL algorithm, not the model — we use HuggingFace transformers to load `Qwen/Qwen3-0.6B-Base`. No DeepSpeed, no FSDP, no vLLM. No trainer classes or callback systems. Just functions and a for-loop.

## References
- [nano-rlvr](https://github.com/karinazad/nano-rlvr)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — GRPO + RLVR for reasoning
- [DeepSeek-Math](https://arxiv.org/abs/2402.03300) — original GRPO paper
- [nanoGPT](https://github.com/karpathy/nanoGPT)