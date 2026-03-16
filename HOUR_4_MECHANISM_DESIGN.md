# HOUR 4: MECHANISM DESIGN, COOPERATIVE THEORY & APPLICATIONS
## Design Systems that Create the Equilibria You Want (60 minutes)

---

## 🎯 Your Objective
Flip the perspective: **Given a desired outcome, design a game (reward function) that induces rational agents to achieve it.** This is mechanism design—turning normal game theory around.

---

## 4.1: Mechanism Design — "Reverse Game Theory" (20 min)

### The Setup
You are the **principal** designing the rules. Agents are **strategic** and **self-interested**.

**Questions you're answering**:
- How do I incentivize truthful reporting from agents with private information?
- How do I allocate tasks to selfish robots so total efficiency is maximized?
- What reward structure gets multi-agent RL to cooperate?

---

### The Revelation Principle 🔥
**Theorem** (Gibbard-Satterthwaite, Myerson):
Without loss of generality, you can focus on **direct revelation mechanisms** where agents truthfully report their type (private information). Any mechanism's equilibrium outcome can be replicated by a direct revelation mechanism where truth-telling is an equilibrium.

**Implication**: Simplify design by assuming agents report truthfully, then check if you can enforce truthfulness via incentives.

---

### Incentive Compatibility (IC)
A mechanism is **incentive-compatible** if truth-telling is a best response.

**Strong form** (DSIC = Dominant Strategy IC): Truth-telling is a dominant strategy — best regardless of others' reports.

**Weaker form** (BNIC = Bayesian NC): Truth-telling is a Bayesian Nash Equilibrium — best given Bayesian beliefs over others.

---

### The VCG Mechanism (Vickrey-Clarke-Groves) 🏆
**The canonical DSIC mechanism for welfare maximization.**

**Setup**:
- $n$ agents, each with type $\theta_i$ (private preference)
- Outcome $x(\theta_1, \ldots, \theta_n)$ maximizes total welfare: $\sum_i v_i(\theta_i, x)$
- Agent $i$ pays **Clarke tax** = externality they impose on others

**Clarke Tax**:
$$t_i(\theta) = -\sum_{j \neq i} v_j(\theta_j, x^*(\theta_{-i}))$$

where $x^*(\theta_{-i})$ is the outcome if agent $i$ didn't exist.

**Theorem**: Under VCG, truth-telling (reporting true $\theta_i$) is a dominant strategy for each agent.

---

### Your ML Connection: Reward Shaping is Mechanism Design 🤖

When you design MARL reward function:
$$R_i(s, a_1, \ldots, a_n) = \text{task reward}_i + \text{coordination bonus}$$

You're designing a mechanism!
- **Task reward** = what the agent cares about (type)
- **Coordination bonus** = incentive to align with others (mechanism)

**Example**: Robots reaching goals while avoiding collisions.
```python
reward_i = (goal_reached_bonus if reached else distance_penalty) + collision_penalty
```

This is *incentive design*. Poorly designed → reward hacking. Well-designed → emergent cooperation.

---

## 4.2: Cooperative Game Theory & Shapley Values (15 min)

### Non-Cooperative vs. Cooperative

**Non-Cooperative** (so far):
- Agents choose strategies independently
- Solution: equilibrium

**Cooperative** (now):
- Agents form *coalitions* and make *binding agreements*
- They divide the joint payoff
- Solution: fair division

---

### Characteristic Function
$v(S)$ = value (joint payoff) that coalition $S$ can guarantee, regardless of what non-members do.

**Example**: In a 3-robot task
- $v(\{1,2,3\}) = 100$ (all three together maximize task efficiency)
- $v(\{1,2\}) = 60$ (two robots)
- $v(\{1\}) = 10$ (one robot, suboptimal)

---

### The Shapley Value 🎯
**Unique allocation** satisfying 4 axioms:
1. **Efficiency**: Payoffs sum to total value $v(N)$
2. **Symmetry**: Equal contributions get equal payoff
3. **Dummy player**: Non-contributing player gets 0
4. **Additivity**: Payoffs scale with game value

**Formula**:
$$\phi_i(v) = \sum_S \frac{|S|!(n-|S|-1)!}{n!} [v(S \cup \{i\}) - v(S)]$$

**Interpretation**: Average marginal contribution of player $i$ across all coalition orderings.

---

### SHAP: Shapley for AI Explainability 📊
When you compute **SHAP values** for feature attribution:
$$\text{SHAP}_j = \text{Shapley value of feature } j$$

This IS cooperative game theory:
- Coalition = set of features
- Value = model prediction on those features
- Each feature contributes its marginal value

**Example**: LSTM anomaly detector
- Feature = individual sensor
- Value = detection accuracy with/without that sensor
- Shapley = fair attribution of importance

---

## 4.3: Information & Signaling Games (10 min)

### Incomplete Information Games
Players don't know each others' payoff functions (types).

**Model**:
- Type space $\Theta = \Theta_1 \times \ldots \times \Theta_n$
- Prior $F(\theta)$ over types
- Bayesian Nash Equilibrium: beliefs consistent with Bayes' rule

---

### Signaling Games
**Setup**:
- **Sender** (informed) knows own type $\theta_S$
- **Receiver** (uninformed) doesn't know sender's type
- Sender sends signal $m$
- Receiver observes signal, updates beliefs via Bayes, acts $a$
- Payoffs depend on type and action

**Example**: Robot reports "fault detected" signal
- Sender (robot) knows if it's actually faulty
- Receiver (fleet manager) doesn't
- Receiver must decide: repair immediately or wait

---

### Types of Equilibria

**Separating**: Different types send different signals → receiver can perfectly infer type

**Pooling**: All types send same signal → no information revealed

**Semi-separating**: Mix of both

---

### Cheap Talk (No-Cost Signals)
If signals are costless, equilibria are **highly pooling** (little info revealed) unless interests are perfectly aligned.

**Your robotics connection**: If a faulty robot can costlessly report "all systems normal," it will (if it benefits from repair delay). Truthfulness only emerges if incentive-compatible.

---

## 4.4: Algorithmic Game Theory & Efficiency (10 min)

### Price of Anarchy (PoA)
Ratio of **worst equilibrium welfare** to **optimal centralized welfare**.

**Measures**: How much efficiency is lost when agents are selfish?

$$\text{PoA} = \frac{\text{Optimal Welfare}}{\text{Worst NE Welfare}}$$

**Example**: Routing games (Braess's Paradox)
- If you add a new route to ease congestion, everyone still uses selfish routing strategies
- Results: everyone's travel time *increases*!
- PoA can be > 1 (inefficient)

---

### Congestion Games (Always Have Pure Nash)
**Theorem** (Rosenthal): Every congestion game has at least one pure strategy Nash equilibrium.

**Proof**: Via potential function.

**Application**: Multi-robot resource scheduling is a congestion game → pure NE always exists → decentralized coordination works!

---

### No-Regret Learning → Convergence to Equilibrium
If all agents use no-regret algorithms (e.g., online gradient descent with regret bound):

**Theorem** (Foster & Vohra):
- Time-averaged play → **Coarse Correlated Equilibrium**
- With swap-regret minimization → **Correlated Equilibrium**
- In zero-sum → **Nash Equilibrium**

**Your ML connection**: This is why MARL with good learning algorithms works! The algorithm choice (regret minimization) guarantees equilibrium convergence.

---

## Key Takeaways

- ✅ **Mechanism design** = reverse game theory
- ✅ **Revelation Principle** = assume truth-telling, then enforce it
- ✅ **VCG mechanism** = welfare-maximizing DSIC mechanism
- ✅ **Reward shaping = mechanism design** for MARL
- ✅ **Shapley value** = fair allocation of marginal contributions
- ✅ **SHAP** = Shapley values for feature attribution
- ✅ **Signaling games** = incomplete information structures
- ✅ **Price of Anarchy** = efficiency of equilibrium
- ✅ **Congestion games** = always have pure Nash
- ✅ **No-regret learning** → equilibrium convergence

---

## Next: HOUR 5 (Cutting Edge Applications in Modern ML & Robotics)
Bringing it all together.
