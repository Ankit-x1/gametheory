"""
HOUR 1: FOUNDATIONS - Working Code Examples
============================================

Learn game theory by *doing it*. Each example builds on your RL knowledge.
Run with: python 01_foundations_code.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from dataclasses import dataclass
from typing import Tuple, List, Dict
import jax
import jax.numpy as jnp


@dataclass
class Game2x2:
    """Represent a 2x2 normal-form game."""
    name: str
    payoff_matrix: np.ndarray  # Shape (2, 2, 2): [row, col, (p1_payoff, p2_payoff)]
    
    def __post_init__(self):
        assert self.payoff_matrix.shape == (2, 2, 2), "Must be 2x2 game"


# ============================================================================
# EXAMPLE 1: Classic Games
# ============================================================================

def classic_games() -> Dict[str, Game2x2]:
    """Load famous 2x2 games."""
    
    games = {}
    
    # Prisoner's Dilemma
    games['PD'] = Game2x2(
        name="Prisoner's Dilemma",
        payoff_matrix=np.array([
            [(3, 3), (0, 5)],  # Cooperate
            [(5, 0), (1, 1)]   # Defect
        ])
    )
    
    # Matching Pennies (Zero-Sum)
    games['MP'] = Game2x2(
        name="Matching Pennies",
        payoff_matrix=np.array([
            [(1, -1), (-1, 1)],   # Heads
            [(-1, 1), (1, -1)]    # Tails
        ])
    )
    
    # Stag Hunt (Coordination with Risk)
    games['SH'] = Game2x2(
        name="Stag Hunt",
        payoff_matrix=np.array([
            [(4, 4), (3, 0)],   # Hunt Stag
            [(0, 3), (3, 3)]    # Hunt Hare
        ])
    )
    
    # Battle of the Sexes (Multiple Equilibria)
    games['BoS'] = Game2x2(
        name="Battle of the Sexes",
        payoff_matrix=np.array([
            [(2, 1), (0, 0)],   # Opera
            [(0, 0), (1, 2)]    # Football
        ])
    )
    
    # Hawk-Dove (Asymmetric Payoffs)
    games['HD'] = Game2x2(
        name="Hawk-Dove",
        payoff_matrix=np.array([
            [(1, 1), (3, 0)],   # Hawk
            [(0, 3), (2, 2)]    # Dove
        ])
    )
    
    return games


# ============================================================================
# EXAMPLE 2: Finding Nash Equilibria (Pure Strategy Enumeration)
# ============================================================================

def find_pure_nash(game: Game2x2) -> List[Tuple[int, int]]:
    """
    Find all pure strategy Nash equilibria in a 2x2 game.
    
    Strategy: For each cell (i,j):
      - Check if payoff[i,j][0] is best response for Player 1 (max over row i)
      - Check if payoff[i,j][1] is best response for Player 2 (max over col j)
    """
    payoffs = game.payoff_matrix
    nash_equilibria = []
    
    for i in range(2):
        for j in range(2):
            p1_payoff, p2_payoff = payoffs[i, j]
            
            # Check if Player 1 wants to deviate
            p1_best = np.max(payoffs[:, j, 0])  # Best payoff for P1 in column j
            
            # Check if Player 2 wants to deviate
            p2_best = np.max(payoffs[i, :, 1])  # Best payoff for P2 in row i
            
            if p1_payoff == p1_best and p2_payoff == p2_best:
                nash_equilibria.append((i, j))
    
    return nash_equilibria


# ============================================================================
# EXAMPLE 3: Mixed Strategy Nash Equilibrium (2x2 Case)
# ============================================================================

def find_mixed_nash_2x2(game: Game2x2) -> Tuple[float, float]:
    """
    For 2x2 games, compute mixed strategy Nash using indifference conditions.
    
    Let p = probability Player 1 plays row 0
    Let q = probability Player 2 plays col 0
    
    At equilibrium:
    - Player 1 is indifferent: U1(row 0 | q) = U1(row 1 | q)
    - Player 2 is indifferent: U2(col 0 | p) = U2(col 1 | p)
    """
    payoffs = game.payoff_matrix
    
    # Player 1's payoffs
    u1_00, u1_01 = payoffs[0, 0, 0], payoffs[0, 1, 0]
    u1_10, u1_11 = payoffs[1, 0, 0], payoffs[1, 1, 0]
    
    # Player 2's payoffs
    u2_00, u2_10 = payoffs[0, 0, 1], payoffs[1, 0, 1]
    u2_01, u2_11 = payoffs[0, 1, 1], payoffs[1, 1, 1]
    
    # Indifference condition for Player 2: q* makes P1 indifferent
    # u1_00 * q + u1_01 * (1-q) = u1_10 * q + u1_11 * (1-q)
    denom = (u1_00 - u1_01 - u1_10 + u1_11)
    if denom != 0:
        q_star = (u1_11 - u1_01) / denom
        q_star = np.clip(q_star, 0, 1)  # Ensure [0,1]
    else:
        q_star = 0.5
    
    # Indifference condition for Player 1: p* makes P2 indifferent
    denom = (u2_00 - u2_10 - u2_01 + u2_11)
    if denom != 0:
        p_star = (u2_11 - u2_10) / denom
        p_star = np.clip(p_star, 0, 1)
    else:
        p_star = 0.5
    
    return p_star, q_star


# ============================================================================
# EXAMPLE 4: Visualize Games
# ============================================================================

def visualize_game(game: Game2x2, nash_equilibria: List[Tuple[int, int]]):
    """Draw payoff matrix with Nash equilibria highlighted."""
    payoffs = game.payoff_matrix
    strategy_names = ['Strategy 0', 'Strategy 1']
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Draw cells
    for i in range(2):
        for j in range(2):
            p1_payoff, p2_payoff = payoffs[i, j]
            
            # Highlight if Nash equilibrium
            is_nash = (i, j) in nash_equilibria
            edge_color = 'green' if is_nash else 'black'
            linewidth = 4 if is_nash else 1
            
            rect = Rectangle((j, i), 1, 1, fill=False, edgecolor=edge_color, linewidth=linewidth)
            ax.add_patch(rect)
            
            # Draw payoffs
            ax.text(j + 0.25, i + 0.35, f'P1: {p1_payoff}', ha='center', fontsize=10, weight='bold')
            ax.text(j + 0.75, i + 0.65, f'P2: {p2_payoff}', ha='center', fontsize=10, weight='bold')
    
    # Labels
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(['Col: 0', 'Col: 1'])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(['Row: 0', 'Row: 1'])
    
    ax.set_title(f'{game.name} - Green borders = Nash Equilibrium', fontsize=14, weight='bold')
    ax.set_xlabel('Player 2')
    ax.set_ylabel('Player 1')
    
    return fig


# ============================================================================
# EXAMPLE 5: Best Response Dynamics (Simple RL Analogy)
# ============================================================================

def best_response_dynamics(game: Game2x2, iterations: int = 100):
    """
    Simulate best-response dynamics:
    - Player 1 observes P2's current strategy, plays best response
    - Player 2 observes P1's current strategy, plays best response
    - Repeat
    
    This is like alternating policy updates in multi-agent learning.
    """
    payoffs = game.payoff_matrix
    
    # Start with mixed strategies
    p1_strategy = np.array([0.5, 0.5])  # [prob row 0, prob row 1]
    p2_strategy = np.array([0.5, 0.5])  # [prob col 0, prob col 1]
    
    history = {'p1': [p1_strategy.copy()], 'p2': [p2_strategy.copy()]}
    
    for t in range(iterations):
        # P1's best response to P2's current strategy
        p1_payoff_row0 = payoffs[0, :, 0] @ p2_strategy  # E[payoff | play row 0]
        p1_payoff_row1 = payoffs[1, :, 0] @ p2_strategy
        
        if p1_payoff_row0 > p1_payoff_row1:
            p1_strategy = np.array([1.0, 0.0])
        elif p1_payoff_row1 > p1_payoff_row0:
            p1_strategy = np.array([0.0, 1.0])
        else:
            p1_strategy = np.array([0.5, 0.5])  # Indifferent
        
        # P2's best response to P1's current strategy
        p2_payoff_col0 = payoffs[:, 0, 1] @ p1_strategy
        p2_payoff_col1 = payoffs[:, 1, 1] @ p1_strategy
        
        if p2_payoff_col0 > p2_payoff_col1:
            p2_strategy = np.array([1.0, 0.0])
        elif p2_payoff_col1 > p2_payoff_col0:
            p2_strategy = np.array([0.0, 1.0])
        else:
            p2_strategy = np.array([0.5, 0.5])
        
        history['p1'].append(p1_strategy.copy())
        history['p2'].append(p2_strategy.copy())
    
    return history


def plot_dynamics(game: Game2x2, history: Dict):
    """Plot convergence of best-response dynamics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    p1_history = np.array(history['p1'])
    p2_history = np.array(history['p2'])
    
    ax1.plot(p1_history[:, 0], label='P1: Prob(Strategy 0)', linewidth=2)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel('Probability')
    ax1.set_xlabel('Iteration')
    ax1.set_title(f'Player 1 Best-Response Dynamics\n{game.name}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(p2_history[:, 0], label='P2: Prob(Strategy 0)', linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Probability')
    ax2.set_xlabel('Iteration')
    ax2.set_title(f'Player 2 Best-Response Dynamics\n{game.name}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    return fig


# ============================================================================
# MAIN: Run Everything
# ============================================================================

def main():
    print("=" * 80)
    print("HOUR 1: FOUNDATIONS - NASH EQUILIBRIUM COMPUTATION")
    print("=" * 80)
    
    games = classic_games()
    
    for game_name, game in games.items():
        print(f"\n{'='*80}")
        print(f"Game: {game.name}")
        print(f"{'='*80}")
        
        print("\nPayoff Matrix:")
        print("         Strategy 0    Strategy 1")
        for i in range(2):
            for j in range(2):
                p1, p2 = game.payoff_matrix[i, j]
                print(f"{'  '*(j==0)}{i}: ({p1:2d}, {p2:2d})", end="  ")
            if i == 0:
                print()
        print("\n")
        
        # Find pure Nash equilibria
        pure_nash = find_pure_nash(game)
        print(f"Pure Strategy Nash Equilibria: {pure_nash}")
        
        for idx in pure_nash:
            p1_payoff, p2_payoff = game.payoff_matrix[idx]
            print(f"  At {idx}: Player 1 gets {p1_payoff}, Player 2 gets {p2_payoff}")
        
        # Compute mixed strategy Nash
        p_star, q_star = find_mixed_nash_2x2(game)
        print(f"\nMixed Strategy Nash: P1 plays strategy 0 with prob {p_star:.3f}, P2 with prob {q_star:.3f}")
        
        # Visualize
        fig = visualize_game(game, pure_nash)
        fig.savefig(f'game_{game_name}_equilibrium.png', dpi=150, bbox_inches='tight')
        print(f"Saved visualization to game_{game_name}_equilibrium.png")
        
        # Best response dynamics
        history = best_response_dynamics(game, iterations=50)
        fig = plot_dynamics(game, history)
        fig.savefig(f'game_{game_name}_dynamics.png', dpi=150, bbox_inches='tight')
        print(f"Saved dynamics to game_{game_name}_dynamics.png")
        
        plt.close('all')
    
    print("\n" + "="*80)
    print("✅ HOUR 1 Complete!")
    print("="*80)
    print("\n📚 Key Takeaways:")
    print("  1. Nash Equilibria are fixed points: no one wants to deviate")
    print("  2. Some games have pure NE (deterministic), some need mixed (randomized)")
    print("  3. Best-response dynamics show convergence patterns")
    print("  4. Your RL policies are learning to find NE in multi-agent settings!")


if __name__ == '__main__':
    main()
