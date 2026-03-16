# HOUR 2: EQUILIBRIUM THEORY & COMPUTATION
## How to Calculate Equilibria and Why It Matters for MARL (60 minutes)

---

## 🎯 Your Objective
Understand **how equilibria are computed algorithmically**, when they're **unique vs. multiple**, and why this affects your MARL system's stability and convergence.

---

## 2.1: Best Response and Fixed Points (15 min)

### The Core Insight
A **Nash Equilibrium is a fixed point of the best-response correspondence**.

**Definition**: Best response of player $i$ to others' strategies $s_{-i}$ is:
$$BR_i(s_{-i}) = \arg\max_{s_i} u_i(s_i, s_{-i})$$

**At Nash Equilibrium**: Each player is best-responding to the others:
$$s_i^* \in BR_i(s_{-i}^*) \quad \forall i$$

### RL Connection: Actor-Critic Algorithms
Your PPO/SAC pipeline alternates:
1. **Policy evaluation**: Compute value function given current policy
2. **Policy improvement**: Update policy to be greedy w.r.t. value function

This is exactly computing best responses! In MARL, each agent does this independently, but:
- **Agent 1's value function depends on Agent 2's policy**
- **Agent 2's value function depends on Agent 1's policy**
- **Both are changing simultaneously** ← This breaks stationarity!

---

## 2.2: Computational Methods for Nash Equilibrium

### Method 1: Support Enumeration (Small Games)
For 2x2 games, we already did this. For larger games:

```
For each possible "support" (which strategies are played with prob > 0):
  Set up indifference equations
  Solve linear system for mixed probabilities
  Check if solution is valid (probs ∈ [0,1])
```

**Complexity**: Exponential in number of strategies. Only works for tiny games.

### Method 2: Lemke-Howson Algorithm (2-Player Games)
Elegant pivoting method for 2-player games. Finds Nash by:
1. Start at fully mixed artificial equilibrium
2. Pivot out artificial equilibrium until you reach real Nash

**Complexity**: Exponential worst-case, but fast in practice for small games.

### Method 3: Linear Programming (2-Player Zero-Sum)
**Key theorem** (von Neumann, 1928): For 2-player zero-sum games:

$$\max_{\sigma_1} \min_{\sigma_2} \sigma_1^T A \sigma_2 = \min_{\sigma_2} \max_{\sigma_1} \sigma_1^T A \sigma_2$$

This is an LP! Solvable in polynomial time.

**For you**: Adversarial training (GANs, robust control) is solving a 2-player zero-sum game. It's an LP in theory, but gradient descent doesn't solve LPs—it cycles, which is why GANs are unstable.

### Method 4: Support Enumeration for General N-Player Games
**Complexity**: PPAD-complete (probably harder than NP, definitely not polynomial).

**What PPAD means**: Finding Nash in general N-player games is fundamentally hard. Your MARL training converging to NE is not guaranteed, and likely costly.

---

## 2.3: Refinements of Nash Equilibrium

### Problem: Nash is Too Permissive
A game can have *many* Nash equilibria, some involving implausible "threats."

**Example** (Trust Game, Sequential):
```
Player 1 chooses: Trust or Defect
  If Trust → Player 2 chooses: Reward or Betray
    Reward: (2, 2)
    Betray: (-1, 3)
  If Defect: (0, 0)
```

**Two Nash Equilibria**:
1. (Trust, Reward): "We trust each other" — payoff (2, 2)
2. (Defect, Betray): "I defect because if you trusted me, I'd betray" — payoff (0, 0)

Both are NE! But (2,2)——the good one——involves an off-equilibrium threat that's not credible.

### Subgame Perfect Equilibrium (SPE)
**Solution**: A Nash Equilibrium that remains Nash in *every subgame*.

**Method**: **Backward Induction**
```
1. Start at terminal nodes
2. At each decision node, choose action that maximizes payoff
3. Work backward to root
```

**For the Trust Game**:
- At P2's node (given Trust happened): Betray gives 3, Reward gives 2 → Betray
- Knowing this, P1 gets -1 from Trust or 0 from Defect → Defect
- **SPE outcome**: (Defect, -) gives (0, 0)

This eliminates the unrealistic scenario where P2 irrationally rewards P1.

### Your Robotics Connection
In multi-robot sequential coordination:
- Robot A hands off object to Robot B
- Robot B can choose to catch or drop it
- **Non-credible threat**: Robot A threatens to damage the object if B drops it
- **SPE eliminates this**: Robot A knows B will only catch if it benefits B

---

### Trembling Hand Perfect Equilibrium
**Idea**: Robust to small "mistakes" (trembles) in play. Forces players to best-respond even to off-equilibrium paths.

**For you**: More relevant for **robust control design**. A policy that's "fragile" to small perturbations isn't trembling-hand perfect.

---

### Bayesian Nash Equilibrium (BNE)
**Setting**: Incomplete information — players don't know opponents' payoff functions (types).

**Formal model**:
- Each player $i$ has type $\theta_i$ drawn from prior $F(\theta)$
- Each player has equilibrium strategy $\sigma_i(\theta_i)$ (action as function of type)
- Equilibrium: Each player maximizes expected payoff given beliefs over others' types

**For you**: Your robots don't know each other's internal parameters (motor constants, sensor biases). This is incomplete information. BNE is the right solution concept.

---

## 2.4: Minimax Theorem & Connection to Adversarial ML (20 min)

### The Theorem (von Neumann, 1928)
For every finite 2-player zero-sum game with payoff matrix $A$ to Player 1:

$$\max_{x} \min_{y} x^T A y = \min_{y} \max_{x} x^T A y \quad = \quad v^*$$

**In words**: 
- Player 1 can guarantee payoff $v^*$ by playing the optimal mixed strategy (maxmin)
- Player 2 can guarantee Player 1 gets at most $v^*$ by playing the optimal mixed strategy (minmax)
- They're equal! The saddle point exists.

### SAT Solver Version (for your brain)
```
Player 1's optimal strategy: "I'll play x* to maximize my worst-case outcome"
Player 2's optimal strategy: "I'll play y* to minimize P1's best-case outcome"

At equilibrium: These are the same value v*
```

---

## 2.5: GANs as Two-Player Zero-Sum Games

### The GAN Objective
```
min_G max_D E_x[log D(x)] + E_z[log(1 - D(G(z)))]
```

Rearranging:
```
min_G max_D f(G, D)
```

**This is a zero-sum game** where:
- D maximizes: ability to distinguish real from fake
- G minimizes: D's ability to distinguish

### Why Training is Hard: Gradient Descent Doesn't Find Saddle Points
**Fact**: In general games (even 2-player zero-sum), simultaneous gradient descent can cycle endlessly.

**Example**: Matching Pennies
```
        Player 2: Left    Player 2: Right
P1: Up   (1, -1)          (-1, 1)
P1: Down (-1, 1)          (1, -1)
```

Optimal mixed: Both play Left/Right with 50/50.

If you run gradient descent:
- P1 sees P2 playing mostly Left → P1 plays Up
- P2 sees P1 playing mostly Up → P2 plays Right
- P1 sees P2 playing mostly Right → P1 plays Down
- P2 sees P1 playing mostly Down → P2 plays Left
- ... and it cycles forever

### Why GANs Fail: The Culprit
Traditional GAN training uses simultaneous gradient descent on both G and D. This can cycle like the Matching Pennies example above.

### Fixes: Game-Theoretic Optimization Methods
1. **Spectral Normalization**: Force D to be Lipschitz continuous → smoother landscape
2. **WGAN (Wasserstein GAN)**: Use Wasserstein distance (optimal transport problem) instead of JS divergence
3. **Extragradient Methods**: From variational inequality literature—provably converge to saddle points
4. **Optimistic Adam**: Variant of Adam that converges for zero-sum games

---

## 2.6: Correlated Equilibrium

### Motivation: Beyond Nash

**Nash Equilibrium**: Players randomize *independently*.

**Correlated Equilibrium**: Players observe a *correlated signal* from a mediator and remain willing to follow it.

**Formal definition**: A distribution $\sigma$ over strategy profiles is correlated equilibrium if:
$$\sum_{s_{-i}} \sigma(s_i, s_{-i}) u_i(s_i, s_{-i}) \geq \sum_{s_{-i}} \sigma(s_i, s_{-i}) u_i(s'_i, s_{-i})$$
for all players $i$ and all strategy pairs $(s_i, s'_i)$.

**In words**: Given you observe signal for action $s_i$, you don't want to deviate to $s'_i$.

### Example: Traffic Lights (Coordination)
Without signal:
- 2 cars at intersection could collide (risky coordination)
- Or both wait unnecessarily (inefficient coordination)

With traffic light signal:
- Car 1 sees "Go" → confident Car 2 sees "Stop"
- Each follows signal, efficient crossing
- Everyone happy

**The set of correlated equilibria**: A *convex polytope* (solvable by LP).
**The set of Nash equilibria**: Generally *non-convex* (hard to solve).

### Why This Matters for MARL
**Regret Minimization Theorem** (Foster & Vohra, Fudenberg & Levine):
If all agents use *no-regret algorithms* (like Hedge, EXP3, online gradient descent):
- Time-averaged play converges to the set of **correlated equilibria**
- NOT to Nash equilibrium

**Implication**: Multi-agent systems with good learning algorithms naturally converge to correlated equilibria. This is why MARL is tractable!

---

## Key Takeaways
- ✅ **Best-response dynamics** = alternating policy updates (your RL framework)
- ✅ **Zero-sum 2-player** = polynomial solvable (LP)
- ✅ **General N-player** = PPAD-hard (likely intractable)
- ✅ **Subgame Perfect Equilibrium** = backward induction (sequential games)
- ✅ **Minimax theorem** = foundation of adversarial ML
- ✅ **Gradient descent on zero-sum games** = can cycle (GAN instability)
- ✅ **Correlated Equilibrium** = natural outcome of regret minimization
- ✅ **No-regret learning** → convergence to tractable equilibria

---

## Next: HOUR 3 (Dynamic Games, Repeated Games & RL Connections)
Where game theory fully merges with RL.
