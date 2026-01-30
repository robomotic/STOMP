# FCSTOMP

Implementation of the STOMP (SubTask, Option, Model, Planning) algorithm from "Reward-Respecting Subtasks for Model-Based Reinforcement Learning" by Sutton et al. (2023).

## Overview

STOMP is a model-based reinforcement learning algorithm that learns **reward-respecting subtasks** - temporal abstractions that account for rewards accumulated along the way to subgoals, not just reaching the subgoal itself.

Key features:
- **Reward-respecting options**: Options that avoid negative rewards while reaching subgoals
- **Linear expectation models**: Efficient models for planning with options
- **Approximate Value Iteration**: Planning using learned option models
- **Gymnasium compatibility**: Standard RL environment interface

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/fcstomp.git
cd fcstomp

# Install with uv
uv sync --all-extras
```

## Quick Start

```python
from fcstomp import STOMP, run_stomp_experiment
from fcstomp.envs import TwoRoomGridWorld

# Create environment
env = TwoRoomGridWorld()

# Run STOMP algorithm
stomp, results = run_stomp_experiment(
    env=env,
    option_steps=10000,    # Steps for learning options
    model_steps=10000,     # Steps for learning models
    planning_steps=3000,   # Planning iterations
    verbose=True,
)

# Get planned value
value = stomp.get_planning_value(env.start_state)
print(f"Planned value of start state: {value:.4f}")
```

## Environments

### Two-Room GridWorld

A 15x8 grid (from paper's Section 3) with two rooms connected by a hallway. Features a negative reward region that reward-respecting options learn to avoid.

```
# # # # # # # # # # # # # # #   (perimeter wall)
# . - - - - . # . . . . . . #
# . - - - - . # . . . . . . #
# S - - - - . H . . . . . . #   (S=Start, H=Hallway)
# . - - - - . # . . . . . . #
# . - - - - . # . . . . . . #
# . . . . . . # . . . G . . #   (G=Goal)
# # # # # # # # # # # # # # #   (perimeter wall)

S = Start (1,4), G = Goal (10,1), H = Hallway (7,4) - paper coordinates
# = Wall (perimeter + central divider), - = Negative reward region
```

The central wall at column 7 divides the grid into two rooms, with only the hallway providing passage. The gray region (-) spans columns 2-5, rows 1-5 in code coordinates.

### Four-Room GridWorld

An 11x11 grid with four rooms connected by four hallways. Supports stochastic dynamics where intended actions succeed with probability 2/3.

## Algorithm

STOMP follows a four-stage progression:

1. **SubTask**: Define reward-respecting subtasks for reaching hallway states
2. **Option**: Learn option policies and value functions off-policy
3. **Model**: Learn linear expectation models for options
4. **Planning**: Use Approximate Value Iteration with learned models

### Key Equations

**TD Error (Eq. 6)** - Implemented in `src/fcstomp/learning/td.py:19-45`:
```
delta(c, z, v, v', beta) = c + beta*z + gamma*(1-beta)*v' - v
```

**UWT Procedure (Eq. 8)** - Implemented in `src/fcstomp/learning/td.py:167-206`:
```
e <- rho * (e + gradient)    # Update trace with importance sampling
w <- w + alpha * delta * e   # Update weights
e <- gamma * lambda * (1-beta) * e  # Decay trace
```

**Reward-Respecting Stopping Value (Eq. 5)** - Implemented in `src/fcstomp/core/gvf.py`:
```
z^i(s) = w^T x(s) - w_i x_i(s) + w_bar^i x_i(s)
```

**Algorithm 10: Off-Policy Option Learning** - Implemented in `src/fcstomp/learning/option_learning.py:68-167`

This is the core learning algorithm for reward-respecting options. For each subtask i, on every environment step (S_t, A_t, R_{t+1}, S_{t+1}), the algorithm performs:

```python
# 1. Compute importance sampling ratio (line 103-105)
# Allows learning option policy π^i from behavior policy μ
rho = pi_option(A_t|S_t) / mu(A_t|S_t)

# 2. Get stopping probability and stopping value (lines 108-117)
beta = option.get_termination_probability(S_{t+1})  # β^i(S_{t+1})
z = option.get_stopping_value(S_{t+1})              # z^i(S_{t+1})

# 3. Get cumulant (reward for reward-respecting subtasks) (line 120)
c = subtask.cumulant(S_t, R_{t+1}, S_{t+1})  # Usually R_{t+1}

# 4. Compute TD error using Eq. 6 (lines 127-134)
delta = c + beta*z + gamma*(1-beta)*v_next - v_current

# 5. Update value function weights w^i (first UWT call, lines 136-147)
# e^i ← ρ(e^i + ∇v̂)
# w^i ← w^i + α·δ·e^i
# e^i ← γλ(1-β)·e^i
UWT(w^i, e^i, features, alpha, delta, rho, gamma, lambda, beta)

# 6. Update policy parameters θ^i (second UWT call, lines 149-161)
# e'^i ← ρ(e'^i + ∇ln π)
# θ^i ← θ^i + α'·δ·e'^i
# e'^i ← γλ'(1-β)·e'^i
UWT(theta^i, e_policy^i, grad_log_pi, alpha_policy, delta, rho, gamma, lambda_policy, beta)
```

**Key Implementation Details:**

| Paper Notation | Code Location | Description |
|----------------|---------------|-------------|
| ρ^i_t | `option_learning.py:103-105` | Importance sampling ratio |
| β^i(S_{t+1}) | `option_learning.py:108-113` | Stopping probability from subtask |
| z^i(S_{t+1}) | `option_learning.py:115-117` | Stopping value (Eq. 5) |
| δ | `option_learning.py:127-134` | TD error using `td.td_error()` |
| UWT for w^i | `option_learning.py:136-147` | Value function update |
| UWT for θ^i | `option_learning.py:149-161` | Policy parameter update |

The **UWT (UpdateWeights&Traces)** procedure from Eq. 8 is implemented in `src/fcstomp/learning/td.py:167-206`:

```python
def update_weights_and_traces(weights, eligibility, gradient, alpha, td_error, rho, gamma, lambda_, beta):
    # e ← ρ(e + ∇)  - accumulate trace with importance sampling
    eligibility[:] = rho * (eligibility + gradient)

    # w ← w + αδe  - update weights proportional to trace
    weights += alpha * td_error * eligibility

    # e ← γλ(1-β)e  - decay trace (faster decay when stopping)
    eligibility *= gamma * lambda_ * (1 - beta)
```

**Approximate Value Iteration (Eq. 19)** - Implemented in `src/fcstomp/planning/avi.py`:
```
w <- w + alpha * [max_o [r_hat(x,o) + v_hat(n_hat(x,o), w)] - v_hat(x,w)] * grad_w v_hat(x,w)
```

## Project Structure

```
src/fcstomp/
├── core/                   # Core RL components
│   ├── features.py         # Feature representations (tabular)
│   ├── gvf.py              # General Value Functions, stopping values (Eq. 5)
│   ├── policy.py           # Softmax policy with linear preferences (Eq. 11)
│   └── value_function.py   # Linear value function
├── envs/                   # Gymnasium environments
│   ├── base.py             # BaseGridWorld class
│   ├── two_room.py         # Two-room gridworld (Figure 1)
│   └── four_room.py        # Four-room gridworld (Section 7)
├── learning/               # Learning algorithms
│   ├── td.py               # TD error (Eq. 6), UWT procedure (Eq. 8)
│   ├── option_learning.py  # Algorithm 10: Off-policy option learning
│   └── model_learning.py   # Model learning (Eq. 17)
├── models/                 # Learned models
│   └── expectation.py      # Linear expectation models (Eq. 16)
├── options/                # Options framework
│   └── option.py           # Option, PrimitiveOption, LearnedOption
├── planning/               # Planning algorithms
│   └── avi.py              # Approximate Value Iteration (Eq. 19)
└── stomp.py                # Main STOMP orchestration class

experiments/                # Experiment scripts
├── figure1.py              # Generate Figure 1 (environment + policies)
├── figure2.py              # Generate Figure 2 (learning curves)
├── two_room.py             # Two-room experiments
└── four_room.py            # Four-room experiments (Section 7)

figures/                    # Generated figures
├── figure1.png             # Environment and option policies
└── figure2.png             # Learning progress curves

tests/                      # Test suite
└── test_envs.py            # Environment tests
```

## Running Experiments

```bash
# Generate Figure 1 (environment visualization)
uv run python experiments/figure1.py

# Generate Figure 2 (learning curves, 100 runs)
uv run python experiments/figure2.py

# Two-room experiment
uv run python experiments/two_room.py

# Four-room experiment (replicates Section 7)
uv run python experiments/four_room.py

# Run tests
uv run python -m pytest tests/ -v

# Generate Figure 1 planning progress plot (slow, ~2 min)
uv run python -m pytest tests/test_planning_figure1.py -v -s -m slow
```

## Figure 1: Planning Progress Test

The test suite includes a comprehensive recreation of Figure 1 from the paper, showing planning progress with different option configurations. Located in `tests/test_planning_figure1.py`.

### Expected Results

The plot shows three conditions converging to the optimal value $v_*(s_0) \approx 0.843$:

1. **Blue (Actions + reward-respecting option)**: Converges fastest (~4000 ops)
2. **Green (Actions only)**: Converges in the middle (~8000 ops)
3. **Red (Actions + shortest-path option)**: Converges slowest (~10000 ops)

**Note on Environment Size**: Our two-room gridworld has 73 states compared to ~45 states in the paper's environment. This larger state space requires more look-ahead operations for convergence (12,000 vs ~5,000 in the paper). The relative ordering and behavior of the three conditions remains consistent with the paper's results.

**State Count Discrepancy**: The paper's Figure 1 shows a smaller grid (~7x9 with ~45 accessible states). Our implementation follows the paper's Section 3 description which specifies a 15x8 grid with perimeter walls, resulting in:
- Total grid: 15 columns x 8 rows = 120 cells
- Wall cells: 47 (perimeter walls + central dividing wall)
- Accessible states: 120 - 47 = **73 states**

The paper's figure appears to be a simplified visualization, while our code implements the full dimensions from Section 3.

![Figure 1: Planning Progress](figures/figure1_planning_progress.png)

### Key Implementation Details

#### 1. Look-Ahead Operations (X-Axis)

The paper's x-axis is "Number of planning look-ahead operations", where each operation = evaluating one model's backed-up value. This is critical for fair comparison:

- **Actions only**: 4 models → each planning step = 4 look-ahead ops
- **With option**: 5 models → each planning step = 5 look-ahead ops

At the same x-value, actions-only has done MORE update steps than conditions with options. This explains why adding a "bad" option (shortest-path) can slow down planning.

```python
# Correct: Track look-ahead operations
while planner.total_lookups < max_lookups:
    planner.plan_step(features)
    # Record at intervals based on total_lookups, not steps
```

#### 2. Initiation Set for Option Models

The `IdealOptionModel` computes values only for states that should navigate TO the target hallway. Without this, states past the hallway (in the goal room) incorrectly computed cumulative rewards to reach the goal.

```python
def _compute_initiation_set(self, env) -> set:
    """Include only states on the 'approach' side of the hallway."""
    target_pos = env.state_to_pos[self.target_state]
    initiation_set = {self.target_state}
    for state in range(env.n_states):
        pos = env.state_to_pos[state]
        # For two-room: include states with column <= target column
        if pos[1] <= target_pos[1]:
            initiation_set.add(state)
    return initiation_set
```

#### 3. Epsilon Tie-Breaking

When all rewards are 0 (reward-respecting option avoiding negative region), value iteration needs a small epsilon bonus to break ties and propagate features:

```python
epsilon = 1e-6
if next_state == self.target_state:
    # Small bonus for reaching target to break ties
    expected_val = reward + epsilon
```

**Why Tie-Breaking Matters in RL:**

Tie-breaking is a subtle but critical issue in reinforcement learning that can cause algorithms to fail silently. The problem occurs when multiple actions or paths have identical values, leaving the algorithm unable to distinguish between them.

**Common Scenarios:**
1. **Sparse Rewards**: When rewards are only given at goal states, all paths to the goal may have equal value until the reward propagates backward
2. **Zero-Reward Regions**: Areas with no penalties or rewards create value plateaus
3. **Symmetric Environments**: Grid worlds often have multiple equivalent shortest paths

**How Sutton et al. Handle Tie-Breaking:**

In Sutton & Barto's *Reinforcement Learning: An Introduction* (2018), tie-breaking is typically handled by:

1. **Arbitrary Consistent Selection**: Using `argmax` which returns the first index with maximum value. Simple but can create systematic biases.

2. **Random Tie-Breaking**: Randomly selecting among tied actions:
   ```python
   # From Sutton & Barto style pseudocode
   A* = argmax_a Q(S, a)  # with ties broken arbitrarily
   ```
   In practice, this means: "select randomly among actions that maximize Q."

3. **Optimistic Initialization**: Initialize values optimistically (high) so that unvisited states appear attractive, naturally breaking ties toward exploration.

4. **Small Perturbations**: Add infinitesimal differences to create a total ordering. This is the approach we use:
   ```python
   # Our approach: epsilon bonus for reaching target
   expected_val = reward + epsilon  # epsilon = 1e-6
   ```

**Why Our Epsilon Approach Works:**

For the reward-respecting option model, the optimal path avoids all gray cells (reward = 0 everywhere). Without tie-breaking:
- All paths from start to hallway have value = 0
- Value iteration cannot determine which action leads toward the hallway
- The transition features fail to propagate (sum = 0)

With epsilon tie-breaking:
- Reaching the target gives value = ε (tiny positive)
- States one step from target get value = γε
- States two steps away get value = γ²ε
- This creates a gradient that guides value iteration toward the target

This approach is related to the "reward shaping" concept from Ng et al. (1999), but uses an infinitesimal bonus that doesn't change the optimal policy—only breaks ties in its favor.

#### 4. Two-Phase Shortest-Path Computation

The shortest-path option model uses a two-phase approach:

**Phase 1**: Compute the shortest-path POLICY using -1 step cost (minimize steps)
```python
# Value iteration with step_cost = -1 to find shortest path
for action in range(n_actions):
    expected_val = step_cost + gamma * sp_values[next_state]
    if expected_val > best_value:
        best_action = action
        policy[state] = best_action
```

**Phase 2**: Compute ACTUAL environment rewards under that fixed policy
```python
# Use the shortest-path policy but accumulate real rewards
action = policy[state]  # Fixed from Phase 1
reward = env._get_reward(next_pos)  # Actual reward (may be -1 in gray zone)
exp_reward = reward + gamma * expected_rewards[next_state]
```

This correctly models an agent that takes the shortest path (through negative reward region) and experiences actual -1 penalties from gray cells, giving cumulative reward ≈ -4 instead of -6.

#### 5. Model Predictions Comparison

| Model | Cumulative Reward | Why |
|-------|-------------------|-----|
| Reward-respecting | ~0 | Avoids gray cells, optimal path has no penalties |
| Shortest-path | ~-4 | Goes through ~4 gray cells at -1 each |
| Primitive actions | ~0 | Single step, mostly no reward |

The shortest-path option's negative reward underestimates value, hurting planning more than the extra model helps. The reward-respecting option's accurate model (reward ≈ 0) provides a significant planning advantage.

## Figure 2: Option Learning Progress Test

The test suite includes a recreation of Figure 2 from the paper, showing off-policy option learning progress using Algorithm 10. Located in `tests/test_option_learning_figure2.py`.

### What Figure 2 Shows

Figure 2 demonstrates Algorithm 10 (off-policy option learning) finding an optimal option and value function for the reward-respecting hallway subtask:

- **X-axis**: Steps of off-policy experience (0 to 50,000)
- **Left Y-axis (red line)**: RMSE error between estimated $\hat{v}^h$ and optimal $v_*^h$ values
- **Right Y-axis (blue line)**: Estimated value $\hat{v}^h(s_0)$ approaching optimal $v_*^h(s_0) = \gamma^{11} \approx 0.895$
- **Inset**: Optimal option policy arrows showing the reward-respecting path that avoids the gray (negative reward) region. Red cell marks the hallway stopping state.

### Running the Test

```bash
# Quick tests (no plot generation)
uv run python -m pytest tests/test_option_learning_figure2.py -v -k "not slow"

# Generate Figure 2 plot (slow, ~2 min for 100 runs)
uv run python -m pytest tests/test_option_learning_figure2.py::TestFigure2Visualization::test_generate_figure2_plot -v -s
```

### Key Implementation Details

#### Algorithm 10: Off-Policy Option Learning

The test implements the core learning loop from Algorithm 10:

```python
for step in range(n_steps):
    # 1. Behavior policy selects action (uniform random)
    action = rng.integers(0, n_actions)

    # 2. Observe transition
    next_state, reward = env.step(action)

    # 3. Compute importance sampling ratio
    rho = pi_option(action|state) / mu(action|state)

    # 4. Compute TD error with stopping value
    beta = option.get_termination_probability(next_state)
    z = option.get_stopping_value(next_state)
    delta = c + beta*z + gamma*(1-beta)*v_next - v_current

    # 5. Update value function and policy via UWT
    UWT(weights, eligibility, gradient, alpha, delta, rho, gamma, lambda, beta)
```

#### Optimal Value Computation

The optimal option value $v_*^h(s_0)$ represents the expected discounted return for reaching the hallway:

- At target (hallway): $V(h) = 1.0$ (stopping bonus with $\bar{w} = 1$)
- From other states: $V(s) = R + \gamma \cdot V(s')$ for optimal action
- Optimal path avoids negative rewards, so $v_*^h(s_0) \approx \gamma^{11}$ for 11 steps

#### Learning Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `alpha_value` | 0.5 | Value function learning rate |
| `alpha_policy` | 0.1 | Policy learning rate |
| `lambda_value` | 0.9 | Eligibility trace decay (value) |
| `lambda_policy` | 0.9 | Eligibility trace decay (policy) |
| `n_runs` | 100 | Number of runs for averaging |
| `n_steps` | 50,000 | Steps per run |

### Generated Output

![Figure 2: Option Learning Progress](figures/figure2_option_learning.png)

**Note**: The learning dynamics depend heavily on hyperparameters and environment size. Our 73-state environment may require different tuning than the paper's ~45-state environment to achieve identical convergence curves.

## Configuration

The STOMP class accepts various hyperparameters:

```python
stomp = STOMP(
    env=env,
    hallway_indices=None,      # Auto-detect from environment
    bonus_weight=1.0,          # Weight for stopping bonus
    reward_respecting=True,    # Use reward-respecting subtasks
    include_primitives=True,   # Include primitive actions as options
    alpha_option=0.1,          # Option value learning rate
    alpha_policy=0.01,         # Policy learning rate
    alpha_model_r=0.1,         # Reward model learning rate
    alpha_model_p=0.1,         # Transition model learning rate
    alpha_planning=0.1,        # Planning learning rate
    lambda_=0.9,               # Eligibility trace decay
    seed=42,
)
```

## References

Sutton, R. S., et al. (2023). "Reward-Respecting Subtasks for Model-Based Reinforcement Learning." *Artificial Intelligence*, 324, 104001.

## License

MIT License
