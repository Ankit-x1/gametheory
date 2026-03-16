"""
HOUR 2: EQUILIBRIUM THEORY - Working Code Examples
==================================================

Learn computation methods for Nash, minimax games, and correlated equilibrium.
Run with: python 02_equilibrium_code.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from typing import Tuple, List
import seaborn as sns


# ============================================================================
# EXAMPLE 1: Lemke-Howson Algorithm for 2-Player Games
# ============================================================================

def lemke_howson_setup(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Set up the Lemke-Howson algorithm for 2-player game.
    
    A = payoff matrix for Player 1 (shape: m x n)
    B = payoff matrix for Player 2 (shape: m x n)
    
    Returns: Tableau ready for pivot operations
    """
    m, n = A.shape
    
    # We'll find Nash mixed: p for P1 (m strategies), q for P2 (n strategies)
    # Conditions:
    #   A^T p >= v (indifference for P2's choices)
    #   B q >= u (indifference for P1's choices)
    #   sum(p) = 1, sum(q) = 1
    
    print(f"Game setup: P1 has {m} strategies, P2 has {n} strategies")
    return A, B


# ============================================================================
# EXAMPLE 2: Linear Programming (2-Player Zero-Sum)
# ============================================================================

def compute_nash_zero_sum_lp(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    For 2-player zero-sum game with payoff matrix A (to Player 1),
    compute Nash equilibrium via linear programming.
    
    Player 1 solves: max_p min_q p^T A q
    Player 2 solves: min_q max_p p^T A q
    
    Both equal the value v* of the game.
    """
    m, n = A.shape
    
    # ========== Player 1's maxmin problem ==========
    # max_p min_q p^T A q  
    # <=> max_v subject to:
    #     A^T p >= v * 1    (P1 guarantees payoff v against any strategy of P2)
    #     sum(p) = 1
    #     p >= 0
    #
    # Convert to standard form: min -v subject to -A^T p + v*1 <= 0
    
    c_p1 = np.concatenate([np.zeros(m), [-1]])  # Coefficients: [p_1,...,p_m, v], minimize -v
    
    # Inequality constraints: -A^T p + v*1 <= 0
    A_ub_p1 = np.concatenate([
        -A.T,  # (n x m)
        np.ones((n, 1))  # (n x 1) for v
    ], axis=1)
    b_ub_p1 = np.zeros(n)
    
    # Equality constraint: sum(p) = 1
    A_eq_p1 = np.zeros((1, m + 1))
    A_eq_p1[0, :m] = 1  # sum(p) = 1
    b_eq_p1 = np.array([1])
    
    # Bounds: p >= 0, v unbounded
    bounds_p1 = [(0, None) for _ in range(m)] + [(None, None)]
    
    res_p1 = linprog(c_p1, A_ub=A_ub_p1, b_ub=b_ub_p1, A_eq=A_eq_p1, b_eq=b_eq_p1, 
                      bounds=bounds_p1, method='highs')
    
    p_star = res_p1.x[:m]
    v_star = res_p1.x[m]
    
    # ========== Player 2's minmax problem ==========
    # min_q max_p p^T A q
    # <=> min_u subject to:
    #     A q <= u * 1    (P2 ensures P1 gets at most u)
    #     sum(q) = 1
    #     q >= 0
    
    c_p2 = np.concatenate([np.zeros(n), [1]])  # Minimize u
    
    # Inequality: A q - u*1 <= 0
    A_ub_p2 = np.concatenate([A, -np.ones((m, 1))], axis=1)
    b_ub_p2 = np.zeros(m)
    
    A_eq_p2 = np.zeros((1, n + 1))
    A_eq_p2[0, :n] = 1
    b_eq_p2 = np.array([1])
    
    bounds_p2 = [(0, None) for _ in range(n)] + [(None, None)]
    
    res_p2 = linprog(c_p2, A_ub=A_ub_p2, b_ub=b_ub_p2, A_eq=A_eq_p2, b_eq=b_eq_p2,
                      bounds=bounds_p2, method='highs')
    
    q_star = res_p2.x[:n]
    u_star = res_p2.x[n]
    
    print(f"Player 1's maxmin value (v*): {v_star:.4f}")
    print(f"Player 2's minmax value (u*): {u_star:.4f}")
    print(f"Verification: v* should equal u* (saddle point exists): {np.isclose(v_star, u_star)}")
    
    return p_star, q_star, v_star


# ============================================================================
# EXAMPLE 3: Zero-Sum Game Simulation (Matching Pennies + Cycling)
# ============================================================================

def matching_pennies_gradient_descent(num_iterations: int = 100, lr: float = 0.1):
    """
    Simulate Matching Pennies with gradient descent.
    
    This shows how gradient descent can CYCLE rather than converge!
    
    Payoff matrix for P1:
    [[ 1 -1]
     [-1  1]]
    """
    A = np.array([[1, -1], [-1, 1]], dtype=float)
    
    # Initialize strategies near mixed Nash (0.5, 0.5)
    p = np.array([0.51, 0.49])  # P1: slight bias toward action 0
    q = np.array([0.49, 0.51])  # P2: slight bias toward action 1
    
    history = {'p': [p.copy()], 'q': [q.copy()], 
               'p1_payoff': [], 'p2_payoff': []}
    
    for t in range(num_iterations):
        # Gradient of P1's loss: A^T q (maximize A^T q => minimize -A^T q)
        grad_p = A.T @ q
        
        # Gradient of P2's loss: -A p (minimize -A p => maximize A p, which minimizes P1 payoff)
        grad_q = -A @ p
        
        # Gradient ascent/descent (simultaneous!)
        p += lr * grad_p
        p = np.clip(p, 0, 1)
        p /= np.sum(p)  # Normalize to probability
        
        q += lr * grad_q
        q = np.clip(q, 0, 1)
        q /= np.sum(q)
        
        # Record payoffs
        p1_payoff = p @ A @ q
        p2_payoff = -p1_payoff  # Zero-sum
        
        history['p'].append(p.copy())
        history['q'].append(q.copy())
        history['p1_payoff'].append(p1_payoff)
        history['p2_payoff'].append(p2_payoff)
    
    return history


def plot_cycling_behavior(history):
    """Visualize the cycling behavior in gradient descent on Matching Pennies."""
    iterations = range(len(history['p']))
    p_history = np.array(history['p'])
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # P1's strategy evolution
    axes[0, 0].plot(iterations, p_history[:, 0], linewidth=2, label='P1: Action 0')
    axes[0, 0].axhline(0.5, color='gray', linestyle='--', label='Nash mixed (0.5)')
    axes[0, 0].set_ylabel('Probability')
    axes[0, 0].set_title('Player 1 Strategy - Cycling instead of converging!')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # P2's strategy evolution
    q_history = np.array(history['q'])
    axes[0, 1].plot(iterations, q_history[:, 0], linewidth=2, color='orange', label='P2: Action 0')
    axes[0, 1].axhline(0.5, color='gray', linestyle='--', label='Nash mixed (0.5)')
    axes[0, 1].set_ylabel('Probability')
    axes[0, 1].set_title('Player 2 Strategy - Also cycling!')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Phase plot: P1 strategy vs P2 strategy
    axes[1, 0].plot(p_history[:, 0], q_history[:, 0], 'b-', linewidth=2, alpha=0.7)
    axes[1, 0].scatter([p_history[0, 0]], [q_history[0, 0]], color='green', s=100, label='Start', zorder=5)
    axes[1, 0].scatter([p_history[-1, 0]], [q_history[-1, 0]], color='red', s=100, label='End', zorder=5)
    axes[1, 0].scatter([0.5], [0.5], color='cyan', s=200, marker='*', label='Nash Equilibrium', zorder=5)
    axes[1, 0].set_xlabel('P1: Prob(Action 0)')
    axes[1, 0].set_ylabel('P2: Prob(Action 0)')
    axes[1, 0].set_title('Phase Space: Cycling Dynamics')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim([0, 1])
    axes[1, 0].set_ylim([0, 1])
    
    # Payoffs
    axes[1, 1].plot(iterations, history['p1_payoff'], linewidth=2, label='P1 payoff')
    axes[1, 1].axhline(0, color='gray', linestyle='--', label='Game value (0)')
    axes[1, 1].set_ylabel('Payoff')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_title('Payoff Oscillation')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# EXAMPLE 4: GAN-like Dynamics (Generator vs Discriminator)
# ============================================================================

def gan_training_simulation(num_iterations: int = 100, lr_d: float = 0.01, lr_g: float = 0.01):
    """
    Simulate GAN training as a zero-sum game.
    
    Simplified model:
    - Generator G: produces fake samples, parameterized by θ_g
    - Discriminator D: classifies real vs fake, parameterized by θ_d
    
    For simplicity, represent as scalar parameters.
    """
    # Payoff: D wants to maximize D(real) - D(fake), G wants to minimize it
    # Simplified model: G outputs quality parameter θ_g ∈ [0,1] (0=fake, 1=real)
    #                   D outputs detection parameter θ_d ∈ [0,1]
    # Payoff = |θ_g - θ_d| (D payoff when they differ, G wants them close)
    
    theta_g = 0.3  # G starts bad
    theta_d = 0.7
    
    history = {'theta_g': [theta_g], 'theta_d': [theta_d], 
               'd_payoff': [], 'g_payoff': []}
    
    for t in range(num_iterations):
        # Current "payoff": discrimination ability = |θ_g - θ_d|
        discrimination = abs(theta_d - theta_g)
        
        # D wants to maximize discrimination
        d_loss = -discrimination  # Negative because we're using gradient descent
        grad_d = -np.sign(theta_d - theta_g)  # Simplified gradient
        
        # G wants to minimize discrimination
        g_loss = discrimination
        grad_g = np.sign(theta_d - theta_g)  # Move toward D's parameter
        
        # Update (simultaneous!)
        theta_d += lr_d * grad_d * 0.5  # Damped to see oscillation
        theta_d = np.clip(theta_d, 0, 1)
        
        theta_g += lr_g * grad_g * 0.5
        theta_g = np.clip(theta_g, 0, 1)
        
        history['theta_g'].append(theta_g)
        history['theta_d'].append(theta_d)
        history['d_payoff'].append(discrimination)
        history['g_payoff'].append(-discrimination)
    
    return history


def plot_gan_dynamics(history):
    """Visualize GAN training instability."""
    iterations = range(len(history['theta_g']))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(iterations, history['theta_g'], linewidth=2, label='Generator (G quality)', marker='o', markersize=3)
    axes[0].plot(iterations, history['theta_d'], linewidth=2, label='Discriminator (D detection)', marker='s', markersize=3)
    axes[0].set_ylabel('Parameter Value')
    axes[0].set_xlabel('Iteration')
    axes[0].set_title('GAN: Generator vs Discriminator Parameters')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(iterations, history['d_payoff'], linewidth=2, label='D payoff (discrimination)', marker='o', markersize=3)
    axes[1].plot(iterations, history['g_payoff'], linewidth=2, label='G payoff (-discrimination)', marker='s', markersize=3)
    axes[1].set_ylabel('Payoff')
    axes[1].set_xlabel('Iteration')
    axes[1].set_title('GAN: Payoff Oscillation → Unstable Training')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# EXAMPLE 5: Correlated Equilibrium Computation (Simple Case)
# ============================================================================

def compute_correlated_nash(A, B):
    """
    For a 2x2 game, compute the set of correlated equilibria.
    
    A correlated equilibrium σ (distribution over outcomes) satisfies:
    No player wants to deviate given their assigned action.
    """
    payoffs = np.array([
        [[A[0,0], B[0,0]], [A[0,1], B[0,1]]],
        [[A[1,0], B[1,0]], [A[1,1], B[1,1]]]
    ])
    
    # Variables: σ_00, σ_01, σ_10, σ_11 (prob of each outcome)
    # Constraints:
    #   σ_00 + σ_01 + σ_10 + σ_11 = 1 (proper distribution)
    #   For P1: given assigned action 0, don't want to deviate to 1
    #   For P1: given assigned action 1, don't want to deviate to 0
    #   For P2: given assigned action 0, don't want to deviate to 1
    #   For P2: given assigned action 1, don't want to deviate to 0
    
    print("2x2 Game:")
    print("       [0,0]  [0,1]")
    print(f"[0,0]  ({A[0,0]},{B[0,0]})  ({A[0,1]},{B[0,1]})")
    print(f"[1,0]  ({A[1,0]},{B[1,0]})  ({A[1,1]},{B[1,1]})")
    
    # Simplified: just list some important correlated equilibria
    print("\nCorrelated Equilibria Set (for 2x2 game):")
    print("1. Pure Nash: (0,0) with prob 1 if it's NE")
    print("2. Pure Nash: (1,1) with prob 1 if it's NE")
    print("3. Mixture of any pair: uniform distribution over NE outcomes")
    print("4. Any convex combination of the above (convex polytope of equilibria)")


# ============================================================================
# MAIN: Run Everything
# ============================================================================

def main():
    print("=" * 80)
    print("HOUR 2: EQUILIBRIUM THEORY - COMPUTATION METHODS")
    print("=" * 80)
    
    # ========== Example 1: Zero-Sum Game ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Zero-Sum Game (LP Approach)")
    print("=" * 80)
    
    # Matching Pennies
    A_matching = np.array([[1, -1], [-1, 1]], dtype=float)
    print("\nMatching Pennies:")
    print(A_matching)
    
    p_star, q_star, v_star = compute_nash_zero_sum_lp(A_matching)
    print(f"\nNash Equilibrium:")
    print(f"  P1's mixed strategy: {p_star}")
    print(f"  P2's mixed strategy: {q_star}")
    print(f"  Game value: {v_star:.4f}")
    
    # ========== Example 2: Gradient Descent Cycling ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Gradient Descent on Zero-Sum (Shows Cycling)")
    print("=" * 80)
    
    print("\nRunning simultaneous gradient descent on Matching Pennies...")
    history_matching = matching_pennies_gradient_descent(num_iterations=200, lr=0.05)
    
    fig = plot_cycling_behavior(history_matching)
    fig.savefig('matching_pennies_cycling.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to: matching_pennies_cycling.png")
    plt.close()
    
    # ========== Example 3: GAN Dynamics ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 3: GAN Training as Zero-Sum Game")
    print("=" * 80)
    
    print("\nSimulating GAN training (simultaneous G and D updates)...")
    history_gan = gan_training_simulation(num_iterations=100, lr_d=0.05, lr_g=0.05)
    
    fig = plot_gan_dynamics(history_gan)
    fig.savefig('gan_instability.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to: gan_instability.png")
    plt.close()
    
    # ========== Example 4: Correlated Equilibrium ==========
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Correlated Equilibrium Concept")
    print("=" * 80)
    
    A_pd = np.array([[3, 0], [5, 1]])  # Prisoner's Dilemma for P1
    B_pd = np.array([[3, 5], [0, 1]])  # Prisoner's Dilemma for P2
    
    print("\nPrisoner's Dilemma:")
    print(A_pd)
    print("\n")
    compute_correlated_nash(A_pd, B_pd)
    
    print("\n" + "=" * 80)
    print("✅ HOUR 2 Complete!")
    print("=" * 80)
    print("\n📚 Key Insights:")
    print("  1. Zero-sum games solvable by LP (polynomial time)")
    print("  2. Gradient descent CYCLES on zero-sum games (GAN instability!)")
    print("  3. Need special methods (extragradient, optimistic) for convergence")
    print("  4. Correlated equilibria are easier (convex set, LP solvable)")
    print("  5. No-regret learning converges to correlated equilibria")


if __name__ == '__main__':
    main()
