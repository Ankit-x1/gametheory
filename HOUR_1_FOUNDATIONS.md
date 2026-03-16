# HOUR 1: FOUNDATIONS WITH AN ML LENS
## Game Theory for RL Engineers (60 minutes)

---

## 🎯 Your Objective (Don't Skip This)
Build the **right vocabulary and mental model** from scratch—but **never decouple it from your existing RL/control background**. You already know reward shaping, PPO, SAC. Game theory is the language to think *strategically* about what happens when multiple agents learn simultaneously.

---

## 1.1: What Game Theory Actually Is (10 min)

### The ML  (What You Already Know)
In single-agentFraming RL (PPO/SAC):
- **Agent** interacts with **Environment**
- **Reward** guides optimization
- **Policy** converges to some optimal behavior

### Game Theory Framing (What You're Learning)
Game theory is the mathematics of **strategic interaction among rational agents**. The environment is now other agents, and they're *also* learning.

**Reframe for your brain**: Your reward shaping in PPO is *implicitly a game-theoretic design decision*. You're defining payoffs—what kind of strategic behavior do you want to emerge?

### Core Taxonomy (Memorize This)

| Axis | Option A | Option B |
|---|---|---|
| **Players** | 2-player | N-player |
| **Information** | Perfect info | Imperfect/Incomplete |
| **Timing** | Simultaneous | Sequential |
| **Cooperation** | Non-cooperative | Cooperative |
| **Repetition** | One-shot | Repeated |
| **Payoff Structure** | Zero-sum | Non-zero-sum |

**Your first insight**: Every MARL environment fits into this taxonomy. A robot swarm trying to avoid collisions while reaching goals? **N-player, perfect info (each sees state fully), simultaneous actions, cooperative, repeated, non-zero-sum.**

---

## 1.2: Normal Form vs. Extensive Form (15 min)

### Normal Form (The Matrix)
**Definition**: A simultaneous-move game represented as a payoff matrix.

```
          Opponent: Left    Opponent: Right
You: Up   (3, 2)           (1, 4)
You: Down (4, 1)           (2, 3)
```

- Rows = Your strategies
- Columns = Opponent's strategies
- Cells = (Your payoff, Opponent's payoff)

**Your mental model**: This is like **policy evaluation** in RL. Given a fixed opponent strategy (policy), what's your best response?

### Extensive Form (The Tree)
**Definition**: A sequential-move game represented as a decision tree.

```
          You choose Up
         /             \
    Opponent responds  Opponent responds
    Left (payoff 3,2)  Right (payoff 1,4)
```

- Nodes = decision points (states)
- Edges = actions
- Leaves = terminal payoffs

**Your mental model**: This is your **MDP tree**. But now other agents are also making decisions along the way.

### The Bridge: MDPs are Degenerate Games
```
Single-Agent MDP:
  max_π E[∑ γ^t r(s_t, a_t)]
  
2-Player Extensive-Form Game:
  max_π₁ min_π₂ E[∑ γ^t r(s_t, a₁, a₂)]  (adversarial)
  
Multi-Agent Game (General):
  Find (π₁*, π₂*, ..., πₙ*) where each is best-response to others
```

**Critical observation**: MARL is solving an extensive-form game where the environment includes *other learning algorithms* that are themselves optimizing their own objectives.

---

## 1.3: Dominant Strategies & Iterated Elimination (10 min)

### Dominant Strategy
**Definition**: Strategy $s_i$ *dominates* $s_i'$ for player $i$ if:
$$u_i(s_i, s_{-i}) \geq u_i(s_i', s_{-i}) \quad \forall s_{-i}$$

And it's **strictly dominant** if the inequality is strict.

**Example**: Prisoner's Dilemma
```
                Opponent Cooperates    Opponent Defects
You Cooperate   (3, 3)                (0, 5)
You Defect      (5, 0)                (1, 1)
```

For you: **Defect dominates Cooperate** (5 > 3 and 1 > 0). Rational: always defect.

### Iterated Elimination of Dominated Strategies (IEDS)
```
1. Remove all dominated strategies for all players
2. Remove newly dominated strategies in reduced game
3. Repeat until convergence
```

**For you**: This is **policy space pruning before optimization**. If one control strategy is always worse than another across all disturbance conditions, eliminate it analytically.

### Your Robotics Connection
In multi-robot coordination:
- If one formation strategy is always worse than another (e.g., always exposes robots to collision), it's dominated.
- IEDS gives you a way to **prove** convergence to unique outcomes without computing equilibrium.

---

## 1.4: Nash Equilibrium—The Central Concept (25 min)

### Definition
A strategy profile $(s_1^*, s_2^*, \ldots, s_n^*)$ is a **Nash Equilibrium (NE)** if:

$$s_i^* \in \arg\max_{s_i} u_i(s_i, s_{-i}^*)$$

**In words**: No player can improve their payoff by unilaterally deviating, given that all others stick to their equilibrium strategy.

### Pure vs. Mixed Strategies

**Pure Strategy NE**: Each player plays a single, deterministic action.
- Example: (Defect, Defect) in Prisoner's Dilemma

**Mixed Strategy NE**: Each player randomizes over actions.
- Example: In Matching Pennies, both players play Heads/Tails with probability 0.5 each
- This captures behavioral variance (important for adversarial robustness)

### Nash's Existence Theorem (1950)
**Theorem**: Every finite game has at least one Nash Equilibrium (possibly in mixed strategies).

**Proof idea** (Kakutani Fixed-Point Theorem): The best-response correspondence has a fixed point.

**Your implication**: A trained RL policy at convergence in self-play is attempting to find an NE. But gradient descent doesn't *guarantee* NE convergence—it can cycle.

---

## 1.5: Classic Games You Must Internalize

### 1. Prisoner's Dilemma (PD)
```
Payoff Matrix:
                Cooperate    Defect
Cooperate       (3, 3)       (0, 5)
Defect          (5, 0)       (1, 1)

Nash Equilibrium: (Defect, Defect) with payoffs (1, 1)
Pareto Optimal:   (Cooperate, Cooperate) with payoffs (3, 3)
```

**The tragedy**: Both would be better off cooperating, but rational self-interest leads to mutual defection.

**Your MARL connection**: Unless you explicitly design cooperative mechanisms, agents will end up in a PD. This is why **reward shaping is mechanism design**.

---

### 2. Matching Pennies (Zero-Sum)
```
Payoff Matrix (both players):
           Heads    Tails
Heads      (1,-1)   (-1,1)
Tails      (-1,1)   (1,-1)

Pure Strategy NE: None
Mixed Strategy NE: Both play Heads/Tails with probability 0.5
```

**Why this matters**: This is the **foundation of adversarial ML**. When you train a robust CNN against adversarial examples, you're solving this game:
- Attacker minimizes prediction accuracy
- Defender maximizes it
- The equilibrium strategy is stochastic (randomization)

---

### 3. Coordination Game (Battle of the Sexes)
```
               Opera    Football
Opera          (2, 1)   (0, 0)
Football       (0, 0)   (1, 2)

Pure NE: (Opera, Opera) and (Football, Football)
Mixed NE: Both play Opera with prob ~2/3, Football with prob ~1/3
```

**Why this matters**: Multiple equilibria. Which one emerges depends on:
- **History/conventions** (coordination on Opera)
- **Belief about others** (if you think they'll choose Opera, you choose Opera)
- **Communication** (you can talk and agree)

**Your multi-robot connection**: Robot swarm formation control has multiple equilibrium formations. How do they coordinate on one *without* central planning?

---

## 1.6: Reading Guide for Your Codebase

When you look at `nash_1.py` and `new.py`:

1. **nash_1.py**: Finding Nash equilibria in normal-form games
   - This is solving for $(s_1^*, s_2^*, \ldots)$ directly
   - Exhaustive search over strategy profiles
   - **Only works for small, discrete games**

2. **new.py**: Using JaxMARL with JaxNav environment
   - This is an **extensive-form game** (sequential, multi-step)
   - Solving via **policy learning**, not direct computation
   - Each agent's NN policy is evolving over time
   - This is MARL in action

**Your next step**: Understand how independent learners (each agent running PPO locally) interact in JaxNav. Do they converge? Do they cycle?

---

## 1.7: Practical Exercises (After Reading)

### Exercise 1.1: Build Intuition with 2x2 Games
Modify `nash_1.py` to handle:
1. Stag Hunt (coordination with risk)
2. Hawk-Dove (asymmetric payoffs)
3. A custom game of your design

### Exercise 1.2: Trace JaxNav Behavior
Run `new.py` but track:
1. Each agent's individual reward over time
2. Do they cooperate (avoid collisions)?
3. Do they reach goals?
4. What's the emergent behavior?

### Exercise 1.3: Design a Mechanism
Design a reward function modification that turns a Prisoner's Dilemma interaction into cooperation.

---

## Key Takeaways
- ✅ **Game theory** = math of strategic interaction
- ✅ **Normal form** = static, payoff matrix
- ✅ **Extensive form** = dynamic, decision tree (your MDP)
- ✅ **Nash Equilibrium** = stable state where no one unilaterally deviates
- ✅ **Your reward function is mechanism design** (choose payoffs wisely)
- ✅ Every MARL env fits the taxonomy above—use it to reason about dynamics

---

## Next: HOUR 2 (Equilibrium Theory & Computation)
We'll learn *how to compute* equilibria and why some games are easier than others.
