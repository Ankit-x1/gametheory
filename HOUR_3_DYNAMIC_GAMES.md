# HOUR 3: DYNAMIC GAMES, REPEATED GAMES & RL CONNECTIONS
## Where Game Theory Fully Merges with MARL (60 minutes)

---

## 🎯 Your Objective
Bridge static game theory to the temporal, sequential setting of MARL. Understand **stochastic games (Markov games)**, the **Folk Theorem**, and why your multi-agent RL env is solving a dynamic game.

---

## 3.1: Repeated Games & The Folk Theorem (20 min)

### Finitely Repeated Games: Backward Induction Rules
**Example**: Prisoner's Dilemma repeated 2 times.

| Stage | Analysis |
|-------|----------|
| Stage 2 (last) | What's my best move? Defect (dominates Cooperate) |
| Stage 1 | Knowing opponent defects in Stage 2, what's my best move? Defect now too |
| **Outcome** | Defect at every stage — cooperation unravels from the end backward |

**General principle**: In finitely repeated games, finite backward induction removes all gains from cooperation.

---

### Infinitely Repeated Games: The Folk Theorem 🔥

**Setup**:
- Game $(A, B)$ is repeated infinitely
- Discount factor $\gamma \in [0,1)$ (future worth less than present)
- Players discount future payoffs: $\sum_{t=0}^{\infty} \gamma^t r_t$

**Folk Theorem** (Aumann, 1981):
If players are sufficiently patient (γ close to 1), **any payoff profile** 
$(u_1^*, u_2^*, \ldots, u_n^*)$ that:
1. **Dominates the minmax payoff profile** (what each player can force if others don't cooperate)
2. **Is feasible** (achievable by repeated plays)

...can be sustained as a Nash Equilibrium via **trigger strategies**.

### Trigger Strategies (e.g., Grim Trigger)
**Strategy**: 
"Cooperate forever, unless someone deviates. If anyone deviates, defect forever after."

**Payoff analysis**:
- If no one deviates: $\sum_{t=0}^{\infty} \gamma^t \cdot (\text{cooperation payoff})$
- If you deviate now: deviation payoff + $\gamma \cdot (\text{minmax payoff for all future})$

**Equilibrium condition**:
$$\frac{\text{cooperation payoff}}{1-\gamma} \geq \text{deviation payoff} + \frac{\gamma}{1-\gamma} \cdot \text{minmax payoff}$$

**For your ML brain**: 
- High γ (long time horizon) = cooperation sustainable
- Low γ (myopic) = only immediate payoffs matter, defection wins

This is exactly your **RL discount factor** $\gamma$ from PPO/SAC!

---

### Tit-for-Tat Strategy
**Strategy**: "Cooperate on first move, then copy opponent's last move."

**Why it's elegant**:
1. **Cooperative**: Starts with cooperation, matches cooperation
2. **Retaliatory**: Immediately punishes defection (matches it)
3. **Forgiving**: Stops punishing once opponent cooperates again
4. **Transparent**: Opponent can easily understand your strategy

**Axelrod's tournaments** (1984): Tit-for-Tat won against dozens of strategies, even though it's simple.

---

### Your MARL Connection: Cooperation Without Central Control

In multi-robot swarms:
- **No central coordinator** (decentralized)
- **Reputation matters** (repeated interaction)
- **Trigger strategies work** via local observation: "If neighbor doesn't share sensor data, stop cooperating"

---

## 3.2: Stochastic Games (Markov Games) — The Core MARL Framework (20 min)

**This is the mathematical foundation of all modern MARL.**

### Definition
A **stochastic game** (Shapley, 1953):
$$\mathcal{G} = (S, A_1, \ldots, A_n, P, R_1, \ldots, R_n, \gamma)$$

Where:
- $S$ = state space (joint observation if fully observable)
- $A_i$ = action space for player $i$
- $P(s'|s, a_1, \ldots, a_n)$ = transition dynamics
- $R_i(s, a_1, \ldots, a_n)$ = immediate reward for player $i$
- $\gamma$ = discount factor

**Value function** for player $i$:
$$V_i(s) = E\left[\sum_{t=0}^{\infty} \gamma^t R_i(s_t, a_1^t, \ldots, a_n^t) \mid s_0 = s\right]$$

### Key Result: 2-Player Zero-Sum Stochastic Games
**Theorem** (Shapley): Every 2-player zero-sum stochastic game has a unique value $v^*(s)$ for each state, and can be solved by value iteration:

$$v^*(s) = \max_{a_1} \min_{a_2} [R_1(s, a_1, a_2) + \gamma E[v^*(s') | s, a_1, a_2]]$$

This is **minimax value iteration** — exactly what you'd expect!

---

### The Problem: General-Sum Stochastic Games

For general-sum (cooperative/mixed-motive) games:
- **Multiple Nash equilibria** exist per state
- **Computation is hard** (Nash equivalence problem for stochastic games is NP-hard)
- **Uniqueness is lost** for non-zero-sum games

**Why your MARL training is tricky**: You're in general-sum stochastic games, so:
- Convergence not guaranteed
- May converge to different NE depending on initialization
- Non-stationarity: other agents' policies changing

---

## 3.3: Why Independent Learners Fail (and What Works)

### The Problem: Non-Stationarity
Each agent learns as if the environment is stationary (MDP):
$$Q_i(s, a) = R_i(s,a) + \gamma E_{s'} [\max_a Q_i(s')]$$

But the environment **depends on other agents' policies** which are **also changing**!

**Result**: The Markov property breaks, convergence proofs fail.

---

### What Works: MARL Algorithms

#### 1. **Centralized Training, Decentralized Execution (CTDE)**
**Idea**: During training, see all agents' observations. At test time, use only local observations.

**Algorithms**:
- **MADDPG** (Lowe et al., 2017): Shared critic sees $(o_1, o_2)$; actors see only $(o_i)$
- **QMIX** (Rashid et al., 2018): Factorize joint Q-function as monotonic combination of individual Q-functions
  $$Q_{joint}(s, a_1, \ldots, a_n) = \sum_i Q_i(s, a_i) + \text{mixing network}$$
  Guarantees: $\arg\max_{a_1,\ldots,a_n} Q_{joint} = (\arg\max_{a_1} Q_1, \ldots)$ (decentralized execution)

#### 2. **Nash Q-Learning**
Compute Nash at each state:
$$Q_i(s, a_i) = R_i(s, \cdot) + \gamma E_{s'} [V_i^{NE}(s')]$$

where $V_i^{NE}$ is the value at Nash equilibrium of the game at $s'$.

**Convergence**: Guaranteed in zero-sum & cooperative games.

#### 3. **Mean Field Games** (The Scalable Approach)
For N → ∞ agents:
- Each agent solves an optimal control problem interacting with the "mean field" (average distribution of other agents)
- Scales much better than N-player Nash computation

**Your implementation**: Mean Field RL uses empirical mean of neighbors' actions.

---

## 3.4: Mean Field Game Theory (JAX-Friendly!) (15 min)

### The Setup
You have 100 robots. Computing 100-player Nash is intractable. But:
- Each robot has negligible individual impact
- Interaction is through the **distribution** of other robots' states

### MFG Solution
**Fixed-point problem**:
1. **Individual optimization**: Given mean field distribution $\mu(s)$, solve individual MDP
   $$V(s) = \max_a [R(s,a) + \gamma \int P(s'|s,a,\mu) V(s') ds']$$

2. **Consistency**: Optimal behavior reproduces the distribution $\mu$
   $$\mu(s') = \int P(s'|s,a^*,\mu) \mu(s) ds$$

Both must hold simultaneously (fixed-point equation).

### Why It's JAX-Friendly
```python
# Pseudo-code
def mean_field_rl_step(agent_params, mean_field_dist, data):
    # Agent solves MDP given mean field
    loss = negative_td_loss(agent_params, data, mean_field_dist)
    agent_params = update(agent_params, loss)
    
    # Update mean field from empirical behavior
    mean_field_dist = moving_average(agent_behavior)
    
    return agent_params, mean_field_dist
```

JAX: vectorized & JIT-compatible!

---

## 3.5: Extensive Form & Imperfect Information Games (5 min)

### Information Sets
In extensive-form games with imperfect information, a player may not know which "node" they're at.

**Example**: Your robots see partial state (sensor noise, communication delay).

**Information set**: Nodes that are indistinguishable to the player. At any node in an information set, the player must play the same action.

---

### Solution Concepts: Perfect Bayesian Equilibrium (PBE)
Extends SPE to handle beliefs at information sets:
1. Players have beliefs over nodes in their information set
2. Beliefs must be consistent with Bayes' rule (when possible)
3. Actions maximize expected payoff given beliefs

---

### Counterfactual Regret Minimization (CFR)
**Algorithm** for solving large imperfect-information games:

1. At each information set, compute **counterfactual regret** (regret from not playing each action)
2. Use regret to update strategy (positive regret → increase action probability)
3. Iterate until convergence to mixed Nash

**Complexity**: Scales polynomial in problem size (not the actions/states, but the information set structure).

**Used in**: Poker solvers (Libratus), AlphaGo for imperfect-info variants.

---

## Key Takeaways
- ✅ **Folk Theorem** = cooperation sustainable with high discount factor
- ✅ **Trigger strategies** = decentralized cooperation mechanism
- ✅ **Stochastic games** = formal MARL framework
- ✅ **Independent learners fail** due to non-stationarity
- ✅ **CTDE (MADDPG, QMIX)** = fix via centralized training
- ✅ **Nash Q-learning** = compute NE at each state
- ✅ **Mean Field Games** = scale to N→∞ agents
- ✅ **CFR** = solve imperfect-information games

---

## Next: HOUR 4 (Mechanism Design & Cooperative Theory)
Design systems that create the equilibria you want.
