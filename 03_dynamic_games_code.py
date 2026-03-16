"""
HOUR 3: DYNAMIC GAMES & REPEATED GAMES - Working Code Examples
==============================================================

Learn repeated games, stochastic games, and mean field games practically.
Run with: python 03_dynamic_games_code.py
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
import seaborn as sns


# ============================================================================
# EXAMPLE 1: Prisoner's Dilemma Repeated (Trigger Strategies)
# ============================================================================

class RepeatedPDGame:
    """Simulate repeated Prisoner's Dilemma with different strategies."""
    
    # Payoff matrix (per-round)
    # Cooperate: 3 if other cooperates, 0 if other defects
    # Defect: 5 if other cooperates, 1 if other defects
    PAYOFF = {
        ('C', 'C'): (3, 3),
        ('C', 'D'): (0, 5),
        ('D', 'C'): (5, 0),
        ('D', 'D'): (1, 1)
    }
    
    def __init__(self, num_rounds: int = 100, discount: float = 0.9):
        self.num_rounds = num_rounds
        self.discount = discount
        self.history_p1 = []
        self.history_p2 = []
        self.payoffs_p1 = []
        self.payoffs_p2 = []
    
    def cooperate_strategy(self) -> str:
        """Always cooperate."""
        return 'C'
    
    def defect_strategy(self) -> str:
        """Always defect."""
        return 'D'
    
    def tit_for_tat_strategy(self, round_num: int, opponent_history: List[str]) -> str:
        """Cooperate first, then copy opponent's last move."""
        if round_num == 0:
            return 'C'
        return opponent_history[-1]
    
    def grim_trigger_strategy(self, round_num: int, opponent_history: List[str]) -> str:
        """Cooperate until opponent defects, then defect forever."""
        if 'D' in opponent_history:
            return 'D'
        return 'C'
    
    def generous_tit_for_tat_strategy(self, round_num: int, opponent_history: List[str], forgive_prob: float = 0.1) -> str:
        """Tit-for-tat but forgive with probability p."""
        if round_num == 0:
            return 'C'
        if np.random.random() < forgive_prob and opponent_history[-1] == 'D':
            return 'C'  # Forgive
        return opponent_history[-1]
    
    def play(self, strategy_p1, strategy_p2, p1_kwargs: Dict = None, p2_kwargs: Dict = None):
        """
        Play the repeated game.
        
        strategy_p1/p2: callable(round_num, opponent_history) -> 'C' or 'D'
        """
        self.history_p1 = []
        self.history_p2 = []
        self.payoffs_p1 = []
        self.payoffs_p2 = []
        
        p1_kwargs = p1_kwargs or {}
        p2_kwargs = p2_kwargs or {}
        
        for t in range(self.num_rounds):
            # Get actions
            a1 = strategy_p1(t, self.history_p2, **p1_kwargs)
            a2 = strategy_p2(t, self.history_p1, **p2_kwargs)
            
            # Record
            self.history_p1.append(a1)
            self.history_p2.append(a2)
            
            # Get payoffs
            r1, r2 = self.PAYOFF[(a1, a2)]
            self.payoffs_p1.append(r1)
            self.payoffs_p2.append(r2)
        
        return self.total_discounted_payoff(self.payoffs_p1), self.total_discounted_payoff(self.payoffs_p2)
    
    def total_discounted_payoff(self, payoffs: List[float]) -> float:
        """Compute total discounted payoff."""
        total = 0
        for t, p in enumerate(payoffs):
            total += (self.discount ** t) * p
        return total
    
    def plot_results(self, title: str = "Repeated Prisoner's Dilemma"):
        """Visualize results."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        iterations = range(self.num_rounds)
        
        # Actions over time
        actions_p1 = [1 if a == 'C' else 0 for a in self.history_p1]
        actions_p2 = [1 if a == 'C' else 0 for a in self.history_p2]
        
        axes[0].plot(iterations, actions_p1, 'o-', linewidth=2, markersize=4, label='Player 1', alpha=0.7)
        axes[0].plot(iterations, actions_p2, 's-', linewidth=2, markersize=4, label='Player 2', alpha=0.7)
        axes[0].set_ylabel('Action (1=Cooperate, 0=Defect)')
        axes[0].set_xlabel('Round')
        axes[0].set_title(f'{title} - Actions Over Time')
        axes[0].set_ylim([-0.1, 1.1])
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Cumulative payoffs
        cum_payoff_p1 = np.cumsum(self.payoffs_p1)
        cum_payoff_p2 = np.cumsum(self.payoffs_p2)
        
        axes[1].plot(iterations, cum_payoff_p1, 'o-', linewidth=2, markersize=4, label='Player 1 Cumulative', alpha=0.7)
        axes[1].plot(iterations, cum_payoff_p2, 's-', linewidth=2, markersize=4, label='Player 2 Cumulative', alpha=0.7)
        axes[1].set_ylabel('Cumulative Payoff')
        axes[1].set_xlabel('Round')
        axes[1].set_title('Cumulative Payoffs')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


# ============================================================================
# EXAMPLE 2: Discount Factor Effect (Folk Theorem Illustration)
# ============================================================================

def analyze_discount_effect():
    """
    Illustrate Folk Theorem: high discount → cooperation sustainable.
    
    For Grim Trigger in Prisoner's Dilemma:
    Cooperation sustainable if:
    𝑝𝑦𝑓𝑓_c / (1 - γ) ≥ payoff_d + γ/(1-γ) * payoff_minmax
    
    3/(1-γ) ≥ 5 + γ/(1-γ) * 1
    """
    discounts = np.linspace(0, 0.99, 100)
    
    payoff_cooperate = 3
    payoff_defect = 5
    payoff_minmax = 1
    
    # Left side: present value of cooperation
    lhs = payoff_cooperate / (1 - discounts + 1e-10)
    
    # Right side: deviation payoff + present value of minmax
    rhs = payoff_defect + discounts / (1 - discounts + 1e-10) * payoff_minmax
    
    # Sustainable where lhs ≥ rhs
    sustainable = lhs >= rhs
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(discounts, lhs, linewidth=2, label='Payoff from cooperation (PV)')
    ax.plot(discounts, rhs, linewidth=2, label='Temptation to deviate (PV)')
    ax.fill_between(discounts, lhs, rhs, where=sustainable, alpha=0.3, label='Cooperation Sustainable', color='green')
    ax.fill_between(discounts, lhs, rhs, where=~sustainable, alpha=0.3, label='Cooperation NOT Sustainable', color='red')
    ax.set_xlabel('Discount Factor γ')
    ax.set_ylabel('Present Value')
    ax.set_title("Folk Theorem: When is Cooperation Sustainable in Repeated PD?")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Find critical discount
    critical_idx = np.where(np.diff(sustainable.astype(int)))[0]
    if len(critical_idx) > 0:
        critical_gamma = discounts[critical_idx[0]]
        ax.axvline(critical_gamma, color='black', linestyle='--', linewidth=2, label=f'Critical γ ≈ {critical_gamma:.3f}')
    
    return fig


# ============================================================================
# EXAMPLE 3: Simple Stochastic Game (2x2 Grid, 2-Player Zero-Sum)
# ============================================================================

class SimpleStochasticGame:
    """
    2-state, 2-action stochastic game (zero-sum).
    
    State space: {0, 1}
    Action space: {0, 1} for each player
    Payoff matrix per state: Z-shaped
    Transitions: actions affect state
    """
    
    # Payoff at each state (for Player 1; P2 gets negative)
    PAYOFF = {
        0: np.array([[-1, -2], [0, 2]]),    # State 0: (action_p1, action_p2) -> payoff
        1: np.array([[1, 0], [-3, 1]])     # State 1
    }
    
    # Transition: given state and actions, what's next state?
    def transition(self, state: int, action_p1: int, action_p2: int) -> int:
        """Simple deterministic transition."""
        # Stay in state xor based on actions
        if action_p1 == action_p2:
            return state  # Stay
        else:
            return 1 - state  # Switch
    
    def value_iteration(self, max_iterations: int = 100, discount: float = 0.95, epsilon: float = 1e-4):
        """
        Solve 2-player zero-sum stochastic game via minimax value iteration.
        
        V(s) = max_a1 min_a2 [R(s, a1, a2) + γ * E[V(s') | s, a1, a2]]
        """
        # Initialize values
        V = {0: 0.0, 1: 0.0}
        V_history = {'state_0': [], 'state_1': []}
        
        for iteration in range(max_iterations):
            V_old = V.copy()
            
            for state in [0, 1]:
                payoff_matrix = self.PAYOFF[state]
                
                # For each P1 action, find P2's best response, then P1 chooses best among those
                values_for_p1_actions = []
                
                for a1 in [0, 1]:
                    # P2 minimizes given P1's action a1
                    values_for_p2_actions = []
                    for a2 in [0, 1]:
                        immediate_payoff = payoff_matrix[a1, a2]
                        next_state = self.transition(state, a1, a2)
                        future_value = discount * V_old[next_state]
                        total_value = immediate_payoff + future_value
                        values_for_p2_actions.append(total_value)
                    
                    # P2's best response (minimize)
                    min_value = min(values_for_p2_actions)
                    values_for_p1_actions.append(min_value)
                
                # P1 chooses max
                V[state] = max(values_for_p1_actions)
            
            V_history['state_0'].append(V[0])
            V_history['state_1'].append(V[1])
            
            # Check convergence
            if max(abs(V[s] - V_old[s]) for s in [0, 1]) < epsilon:
                print(f"Converged in {iteration + 1} iterations")
                break
        
        return V, V_history
    
    def plot_value_convergence(self, V_history):
        """Plot how values converge over iterations."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        iterations = range(len(V_history['state_0']))
        ax.plot(iterations, V_history['state_0'], linewidth=2, label='Value(State 0)')
        ax.plot(iterations, V_history['state_1'], linewidth=2, label='Value(State 1)')
        ax.set_xlabel('Value Iteration')
        ax.set_ylabel('State Value')
        ax.set_title('Stochastic Game: Value Function Convergence')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig


# ============================================================================
# EXAMPLE 4: Mean Field Approximation
# ============================================================================

def mean_field_game_simple(num_agents: int = 100, num_iterations: int = 50, 
                           grid_size: int = 10, learning_rate: float = 0.1):
    """
    Simple mean field game: agents on a grid trying to reach goal while avoiding crowding.
    
    Individual agents minimize:
    L_i = distance_to_goal + λ * crowding_cost
    
    Where crowding_cost depends on the mean-field distribution of others.
    """
    
    # Initialize agent positions uniformly
    agent_positions = np.random.randint(0, grid_size, size=(num_agents, 2))
    goal = np.array([grid_size - 1, grid_size - 1])
    
    history = {
        'individual_cost': [],
        'mean_field_error': [],
        'positions': []
    }
    
    for iteration in range(num_iterations):
        # Compute current mean-field distribution (occupancy grid)
        occupancy = np.zeros((grid_size, grid_size))
        for pos in agent_positions:
            occupancy[tuple(pos)] += 1
        occupancy /= num_agents  # Normalized mean field
        
        # Each agent computes best response to mean field
        new_positions = agent_positions.copy()
        total_individual_cost = 0
        
        for i in range(num_agents):
            pos = agent_positions[i]
            
            # Compute value for each possible action (4 directions)
            best_action = None
            best_value = float('inf')
            
            for action_idx, (dx, dy) in enumerate([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]):
                next_pos = np.array([pos[0] + dx, pos[1] + dy])
                
                # Stay in bounds
                next_pos = np.clip(next_pos, 0, grid_size - 1)
                
                # Distance to goal
                distance_cost = np.linalg.norm(next_pos - goal)
                
                # Crowding cost (based on mean field occupancy)
                crowding_cost = 5 * occupancy[tuple(next_pos)]
                
                total_cost = distance_cost + crowding_cost
                
                if total_cost < best_value:
                    best_value = total_cost
                    best_action = next_pos
            
            new_positions[i] = best_action
            total_individual_cost += best_value
        
        # Update positions (smoothly)
        agent_positions = agent_positions + learning_rate * (new_positions - agent_positions)
        agent_positions = np.clip(agent_positions, 0, grid_size - 1).astype(int)
        
        # Compute mean-field error: how much do individual optimal plays deviate from equilibrium?
        # (In true MFG, this should go to zero)
        mean_field_error = 0  # Simplified—true error computation is complex
        
        history['individual_cost'].append(total_individual_cost / num_agents)
        history['mean_field_error'].append(mean_field_error)
        history['positions'].append(agent_positions.copy())
    
    return agent_positions, history


def plot_mean_field_convergence(history):
    """Visualize mean field game convergence."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = range(len(history['individual_cost']))
    ax.plot(iterations, history['individual_cost'], linewidth=2, marker='o', markersize=4)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Average Individual Cost')
    ax.set_title('Mean Field Game: Agent Cost Convergence')
    ax.grid(True, alpha=0.3)
    
    return fig


# ============================================================================
# MAIN: Run Everything
# ============================================================================

def main():
    print("=" * 80)
    print("HOUR 3: DYNAMIC GAMES & REPEATED GAMES")
    print("=" * 80)
    
    # ========== Example 1: Repeated PD ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Repeated Prisoner's Dilemma with Strategies")
    print("=" * 80)
    
    game = RepeatedPDGame(num_rounds=50, discount=0.95)
    
    # Scenario 1: All-Defect
    print("\n1️⃣  All Defect vs All Defect:")
    p1_payoff, p2_payoff = game.play(
        game.defect_strategy, 
        game.defect_strategy
    )
    print(f"   P1 total: {p1_payoff:.2f}, P2 total: {p2_payoff:.2f}")
    
    # Scenario 2: Tit-for-Tat
    print("\n2️⃣  Tit-for-Tat vs All Defect:")
    p1_payoff, p2_payoff = game.play(
        game.tit_for_tat_strategy,
        game.defect_strategy
    )
    print(f"   P1 total: {p1_payoff:.2f}, P2 total: {p2_payoff:.2f}")
    
    # Scenario 3: Grim Trigger
    print("\n3️⃣  Grim Trigger vs Tit-for-Tat:")
    p1_payoff, p2_payoff = game.play(
        game.grim_trigger_strategy,
        game.tit_for_tat_strategy
    )
    print(f"   P1 total: {p1_payoff:.2f}, P2 total: {p2_payoff:.2f}")
    
    # Visualize best scenario
    print("\n4️⃣  Generous Tit-for-Tat vs Generous Tit-for-Tat:")
    p1_payoff, p2_payoff = game.play(
        game.generous_tit_for_tat_strategy,
        game.generous_tit_for_tat_strategy,
        p1_kwargs={'forgive_prob': 0.1},
        p2_kwargs={'forgive_prob': 0.1}
    )
    print(f"   P1 total: {p1_payoff:.2f}, P2 total: {p2_payoff:.2f}")
    
    fig = game.plot_results(title="Generous Tit-for-Tat")
    fig.savefig('repeated_pd.png', dpi=150, bbox_inches='tight')
    print("\nSaved to: repeated_pd.png")
    plt.close()
    
    # ========== Example 2: Discount Effect ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Discount Factor Effect (Folk Theorem)")
    print("=" * 80)
    
    fig = analyze_discount_effect()
    fig.savefig('folk_theorem.png', dpi=150, bbox_inches='tight')
    print("Saved to: folk_theorem.png")
    plt.close()
    
    # ========== Example 3: Stochastic Game ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Simple Stochastic Game (Value Iteration)")
    print("=" * 80)
    
    sg = SimpleStochasticGame()
    V, V_history = sg.value_iteration(max_iterations=100, discount=0.95)
    
    print(f"\nConverged Values:")
    print(f"  V(State 0) = {V[0]:.4f}")
    print(f"  V(State 1) = {V[1]:.4f}")
    
    fig = sg.plot_value_convergence(V_history)
    fig.savefig('stochastic_game.png', dpi=150, bbox_inches='tight')
    print("Saved to: stochastic_game.png")
    plt.close()
    
    # ========== Example 4: Mean Field Game ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Mean Field Game (Multi-Agent Coordination)")
    print("=" * 80)
    
    print("Running MFG with 100 agents...")
    final_positions, history = mean_field_game_simple(num_agents=100, num_iterations=50, grid_size=10)
    
    fig = plot_mean_field_convergence(history)
    fig.savefig('mean_field_game.png', dpi=150, bbox_inches='tight')
    print("Saved to: mean_field_game.png")
    plt.close()
    
    print("\n" + "=" * 80)
    print("✅ HOUR 3 Complete!")
    print("=" * 80)
    print("\n📚 Key Insights:")
    print("  1. Trigger strategies enable cooperation in repeated games")
    print("  2. High discount factor (γ) makes cooperation sustainable")
    print("  3. Stochastic games have value functions solved via minimax iteration")
    print("  4. Mean field approximate N-player games tractably")
    print("  5. Your MARL env is solving a stochastic game!")


if __name__ == '__main__':
    main()
