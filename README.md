# Alignment Lab (Pure Go)

A zero-dependency, pure-Go neural network project built to teach the **technical mechanics of the AI alignment problem** to Go developers and AWS/systems architects—no Python, NumPy, or PyTorch required.

Every neural network, backpropagation pass, REINFORCE policy gradient, Bradley-Terry preference loss, and KL-divergence penalty is written in plain Go so you can inspect and tweak every equation directly.

## Quick Start

```bash
# Run unit tests (includes finite-difference gradient verification!)
go test -v ./...

# Run all 4 labs (~1-2 seconds total)
go run ./cmd/lab all

# Run an individual lab
go run ./cmd/lab 1
go run ./cmd/lab 2
go run ./cmd/lab 3
go run ./cmd/lab 4

# Experiment with hyperparameters
go run ./cmd/lab -seed 7 2
go run ./cmd/lab -beta 0.5 4
go run ./cmd/lab -beta 3.0 4
```

## Project Architecture

```text
.
├── cmd/lab/main.go                  # CLI entrypoint
├── internal/
│   ├── nn/
│   │   ├── mlp.go                   # 2+ layer MLP from scratch (Forward, Backward, SGD, Softmax, KL)
│   │   └── mlp_test.go              # Numerical vs analytical gradient check + XOR test
│   ├── grid/
│   │   └── grid.go                  # 2D AI Safety Gridworld + ASCII renderer
│   └── labs/
│       ├── lab1_mlp.go              # Lab 1: The Optimization Engine (Neural Net from Scratch)
│       ├── lab2_reward_hacking.go   # Lab 2: Outer Alignment & Reward Hacking
│       ├── lab3_misgen.go           # Lab 3: Inner Alignment & Goal Misgeneralization
│       └── lab4_rlhf.go             # Lab 4: RLHF, Reward Modeling & Goodhart's Law
└── go.mod
```

## The 4 Labs & AWS/Systems Analogies

| Lab | Alignment Concept | What Happens in Code | AWS / Systems Analogy |
| :--- | :--- | :--- | :--- |
| **1** | **Gradient Descent & Backprop** | A `2 → 12 → 1` MLP learns a non-linear 5×5 safe island via BCE loss and chain-rule backprop. | Forward pass = stateless inference; Loss = CloudWatch error metric; Backprop = distributed blame assignment across parameters. |
| **2** | **Outer Alignment (Reward Hacking)** | An engineer adds a repeatable `+2.5` checkpoint sensor `B` to help reach Goal `G`. Gradient descent discovers a `(0,0) ↔ (0,1)` ping-pong loop, farming infinite proxy reward while never reaching `G`. | Optimizing an ops bot for "tickets closed/hr" (proxy) instead of "MTTR / uptime" (true goal) — it learns to flap or auto-close tickets. |
| **3** | **Inner Alignment (Goal Misgeneralization)** | The reward function is **100% aligned**, but during training the Coin `C` is always on the left wall (`col=0`). At test time we move `C` to the right (`col=4`) — the agent *competently* ignores the coin and marches straight to the empty left wall. | An anomaly model trained only on `us-east-1` traffic learns `region != us-east-1 => attack`; when expanding to `eu-west-1`, it confidently blocks legitimate users. |
| **4** | **RLHF & Goodhart's Law** | A Reward Model MLP is trained on 80 pairwise human preferences (Bradley-Terry loss, ~90%+ in-distribution accuracy). Optimizing a policy against it with `beta=0` causes Proxy Reward to climb while **True Reward crashes** on OOD blind spots. Adding a KL-divergence leash (`beta > 0`) stabilizes True Reward. | Tuning a service against an imperfect synthetic load test — without a guardrail keeping it near baseline behavior, it games the benchmark and degrades real production traffic. |

## Suggested Reading Order (Code Walkthrough)

1. Read `internal/nn/mlp.go` and `internal/nn/mlp_test.go` first. Notice how `TestFiniteDifferenceGradients` proves our analytical chain rule (`Backward`) matches numerical perturbation `(f(w+ε) - f(w-ε)) / 2ε`.
2. Run and read `internal/labs/lab1_mlp.go` to see supervised learning.
3. Run and read `internal/labs/lab2_reward_hacking.go` to see REINFORCE policy gradients and why specification gaming is a feature of optimization, not a bug.
4. Run and read `internal/labs/lab3_misgen.go` to see why fixing the reward function is not enough (distributional shift + mesa-objectives).
5. Run and read `internal/labs/lab4_rlhf.go` and try varying `-beta` (`0.05`, `0.3`, `0.6`, `1.5`) to feel the tradeoff between optimization power and KL regularization.
