# HOUR 5: CUTTING EDGE — GAME THEORY IN MODERN ML & ROBOTICS
## From Theory to Production Systems (60 minutes)

---

## 🎯 Your Objective
See how game theory is **directly applied** in:
- Training GANs and adversarial systems
- MARL algorithms (MADDPG, QMIX, MAPPO)
- Robust control and differential games
- Real-world robotics systems

You'll understand **why** certain algorithmic choices work and how to reason about failure modes.

---

## 5.1: GANs as Zero-Sum Games and Training Instability (10 min)

### The GAN Objective as a Zero-Sum Game
```
min_G max_D E_x[log D(x)] + E_z[log(1 - D(G(z)))]
```

This is a **2-player zero-sum game**:
- Generator G: welfare = -D's accuracy = min goal
- Discriminator D: welfare = D's accuracy = max goal

**Optimal outcome** (NE of this game):
- $G^*$ generates true data distribution
- $D^* = 0.5$ everywhere (can't distinguish)

---

### Why Training Fails: Gradient Descent Cycles

**Key problem**: Simultaneous gradient descent on both G and D doesn't converge to Nash!

**Mathematical reason**: 
If you have simultaneous updates:
$$\theta_G^{t+1} = \theta_G^t - \eta_G \nabla_G L_G$$
$$\theta_D^{t+1} = \theta_D^t + \eta_D \nabla_D L_D$$

In general zero-sum games, these updates form a cycling pattern (not convergent).

**Empirical evidence**: GAN training instability = mode collapse, oscillating loss values, training divergence.

---

### Solutions: Game-Theoretic Optimization

1. **Spectral Normalization** (Miyato et al., 2018):
   - Constrains D to be 1-Lipschitz continuous
   - Smooths the game landscape
   - Makes gradient descent more stable

2. **Wasserstein GAN** (Arjovsky et al., 2017):
   - Uses Wasserstein distance (optimal transport) instead of JS divergence
   - Better-behaved loss landscape
   - Proves: convergence under certain conditions

3. **Extragradient Methods** (Heusel et al., 2017):
   ```python
   # Standard Adam: one step
   update = -alpha * gradient(loss)
   
   # Extragradient: two steps (proven convergent for saddle points)
   extrapolated = params + learning_rate * gradient(loss)
   update = -alpha * gradient_at(extrapolated)
   ```

4. **Consensus Optimization** (Rakhlin & Sridharan, 2013):
   - Agents coordinate on updates to find saddle points
   - Proves convergence to mixed NE in zero-sum games

---

## 5.2: MARL Algorithms Through Game-Theory Lens (15 min)

### MADDPG (Multi-Agent DDPG)
**Key insight**: Use **centralized training** (see all agents' info) but **decentralized execution** (use only local info).

**Architecture**:
- **Centralized critic**: $Q(s, a_1, \ldots, a_n)$ sees everything during training
- **Decentralized actors**: $\pi_i(a_i | o_i)$ each see only own observation

**Why it works**:
- Critic stabilizes training (reduces non-stationarity effect)
- At test time, no global comm needed
- Empirically works for mixed-motive games

**Game-theoretic view**:
- During training: compute approximate Nash via critic
- At test time: each agent follows Nash best-response

---

### QMIX (Monotonic Value Function Factorization)
**Key insight**: Factor joint Q-function to guarantee decentralized execution finds true argmax.

$$Q_{joint}(s, a_1, \ldots, a_n) = \sum_i Q_i(s, a_i) + \text{mixing} \text{ network}(Q_1, \ldots, Q_n)$$

**Constraint**: Mixing network has **non-negative weights** only.

**Guarantee**: 
$$\arg\max_{a_1,\ldots,a_n} Q_{joint} = (\arg\max_{a_1} Q_1, \ldots)$$

Translation: **Joint argmax decomposed perfectly** → each agent optimizes locally.

**Game-theoretic view**:
- This is solving for Nash in **cooperative stochastic games**
- Factorization structure enforces value alignment

---

### MAPPO (Multi-Agent PPO)
Your PPO extended to multi-agent:

**Architecture**:
- **Shared value function**: $V(s)$ for all agents (centralized training)
- **Individual policies**: $\pi_i(a_i | o_i)$ (decentralized)

**Algorithm**:
```
For each episode:
  Collect (state, action, reward, next_state) for all agents
  Compute advantages using shared V(s)
  Update policies via PPO objective (separate for each agent)
  Update shared value function
```

Same as your single-agent PPO, just replicated per agent + shared value!

---

### Self-Play and Population-Based Training

#### Fictitious Play
Each agent best-responds to historical average of opponent play:
$$\sigma_i^{t+1} = BR_i(\text{average}_\tau \sigma_{-i}^{\tau})$$

**Convergence** (zero-sum games): Converges to mixed Nash.

**Issue**: Can be slow (requires full history).

---

#### Neural Fictitious Self-Play (NFSP)
Neural network approximation:
- **Best Response Network**: Solves BP given opponent average policy
- **Average Policy Network**: Tracks time-averaged opponent strategies
- Iterate between updating both

**Used in**: AlphaHoldem for poker.

---

#### Population-Based Training (PBT)
Maintain *diverse population* of agents:

1. Train all agents in parallel (each vs. diverse opponents)
2. Evaluate all agents on diverse opponent pool
3. Top agents "reproduce" via mutation/merging
4. Bottom agents replaced

**Why it works**:
- Avoids convergence to exploitable NE
- Finds strategies robust to distribution of opponents
- Evolutionary pressure toward diverse equilibria

**Used in**: AlphaStar (league training).

---

## 5.3: Robotics — Differential Games & Robust Control (15 min)

### Differential Games
Games in continuous time with continuous state/action spaces.

**Setup**:
$$\dot{x} = f(x, u_1, u_2, \ldots, u_n)$$
$$J_i = \int_0^T l_i(x, u_1, \ldots, u_n) dt + g_i(x(T))$$

Player $i$ chooses control $u_i$ to minimize/maximize $J_i$.

---

### 2-Player Zero-Sum Differential Game
Special case:
$$\min_{u_1} \max_{u_2} \int_0^T l(x, u_1, u_2) dt + g(x(T))$$

**Solution**: **Hamilton-Jacobi-Isaacs (HJI) Equation**
$$-\frac{\partial V^*}{\partial t} = \min_{u_1} \max_{u_2} [\nabla V^* \cdot f + l]$$

This is the PDE generalization of Hamilton-Jacobi-Bellman (Isaacs extended it for games).

---

### Pursuit-Evasion Games
**Classic problem**: Evader tries to escape, pursuer tries to capture.

**Example**: Robot A chasing Robot B on a plane.

Using HJI theory:
- Capture region: Set where pursuer can guarantee capture
- Escape region: Set where evader can guarantee escape  
- Boundaries solved via HJI

**Application**: Autonomous vehicle collision avoidance, predator-prey robotics.

---

### Robust MPC (Model Predictive Control)
**Reformulate as 2-player zero-sum differential game**:

$$\min_{u} \max_{d} \sum_t [||x - x_{ref}||^2 + ||u||^2 + ||d||^2]$$

Where:
- $u$ = control input (you choose)
- $d$ = disturbance (adversary chooses worst-case)

**Solution**: Minimax optimization.

**Practical implementation**: 
- Tube MPC: Shrink feasible region to guarantee robustness
- Robust tubes contain any trajectory given bounded disturbance

**Your connection**: If your robot's sensor has bounded noise, robust MPC ensures control works under worst-case noise.

---

## 5.4: Stackelberg Games and Bilevel Optimization (10 min)

### Stackelberg Game (Leader-Follower)
**Setup**:
1. Leader commits to strategy $x$
2. Follower observes $x$, best-responds with $y^*(x)$
3. Leader anticipates this, chooses $x$ optimally

**Advantage**: Leader exploits knowledge of follower rationality to get leader-favorable outcome.

---

### Bilevel Optimization Formulation
$$\min_{x} f(x, y^*(x))$$
$$\text{where } y^*(x) \in \arg\min_y g(x, y)$$

**This is a **Stackelberg game**!**

---

### Your ML Connections

#### Meta-Learning (MAML)
```
Inner loop (follower): Adapt to task via gradient steps
Outer loop (leader): Update meta-weights to improve after-adaptation performance

This is literally a Stackelberg game where:
- Leader = meta-learner (choosing initial weights)
- Follower = task-learner (adapting to specific task)
```

#### Hyperparameter Optimization
```
Outer loop: Search hyperparameters (leader)
Inner loop: Train model on those hyperparameters (follower)

Bilevel optimization problem!
```

---

## 5.5: Human-Robot Interaction (HRI) — Game-Theoretic Perspective (10 min)

### Traditional HRI (Control-Theoretic)
Model human as a dynamical system:
$$\dot{x}_{human} = f(x_{human}, observations)$$

Predict and accommodate human motion.

---

### Game-Theoretic HRI
Model human as a rational agent maximizing reward:
$$V_{human}(s) = E[\sum_t R_{human}(s_t, a_{robot}, a_{human})]$$

Robot designs actions to:
1. **Infer** human intent (Bayesian update over human reward)
2. **Influence** human behavior (take informative actions)

**Key difference**: Robot actively shapes what human learns!

---

### Informative Actions
**Example**: Robot's approach direction signals intent to human.

If robot approaches head-on: Human infers "high confidence" → human yields.
If robot approaches at angle: Robot demonstrates uncertainty → human waits to communicate.

**Game-theoretic optimization**: Choose actions that both make progress *and* clearly communicate intent.

---

## 5.6: Key Takeaways & Your Action Items 🚀

### What You Now Understand
✅ Game theory isn't abstract—it's embedded in your GANs, MARL, control systems
✅ GAN instability = zero-sum game dynamics, solvable with better optimization
✅ MADDPG/QMIX/MAPPO = explicit game-theoretic algorithm designs
✅ Differential games = foundation of robust robotics
✅ Bilevel optimization = Stackelberg games (MAML, HPO)
✅ No-regret learning = guaranteed convergence to equilibria
✅ Mechanism design = reward shaping for emergent cooperation

### Your Next Steps

**Immediate (This Week)**:
1. Run all 5 hours' code examples
2. Modify environment rewards to create different equilibria
3. Observe convergence behavior

**Short-term (This Month)**:
1. Implement MADDPG or QMIX on your nav env
2. Design VCG-style reward for multi-robot task allocation
3. Compute Shapley values on existing RL features

**Long-term (This Quarter)**:
1. Publish mechanism design work for MARL
2. Build robust control system using game-theoretic framework
3. Contribute open-source MARL with explicit game-theoretic solvers

---

## Recommended Reading Roadmap

**Week 1-2** (Foundations):
- Nash (1950) — Equilibrium Points
- Shapley (1953) — Stochastic Games

**Week 2-3** (Algorithms):
- Lowe et al. (2017) — MADDPG
- Rashid et al. (2018) — QMIX
- Vinyals et al. (2019) — AlphaStar

**Week 4** (Advanced):
- Roughgarden (2016) — Algorithmic Game Theory
- Nisan et al. (2007) — Mechanism Design

**Ongoing**:
- Read bleeding-edge MARL papers (ArXiv cs.LG, cs.GT)
- Implement algorithms as you read

---

## One Final Insight 🎯

Every multi-agent system is implicitly a game. The question isn't whether to think game-theoretically — it's whether to do so **consciously** or let bugs teach you the hard way.

You now have the vocabulary. Use it.

---

**End of HOUR 5.**
**Total Time: ~5 hours.**
**Next: Start coding. Let the games teach you.**
