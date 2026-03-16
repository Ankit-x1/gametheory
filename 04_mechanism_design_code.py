"""
HOUR 4: MECHANISM DESIGN - Working Code Examples  
===============================================

Implement VCG mechanism, Shapley values, and signaling games.
Run with: python 04_mechanism_design_code.py
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Callable
from itertools import combinations
import seaborn as sns


# ============================================================================
# EXAMPLE 1: VCG Mechanism for Task Allocation
# ============================================================================

class VCGMechanism:
    """
    Vickrey-Clarke-Groves mechanism for multi-agent task allocation.
    
    Guarantees: Truth-telling is a dominant strategy.
    Objective: Maximize total welfare (sum of agent valuations).
    """
    
    def __init__(self, num_agents: int, num_tasks: int):
        self.num_agents = num_agents
        self.num_tasks = num_tasks
    
    def compute_optimal_allocation(self, valuations: Dict[int, Dict[int, float]]) -> Tuple[Dict, Dict]:
        """
        Find allocation that maximizes total welfare.
        
        valuations[agent_i][task_j] = value agent i gets from doing task j
        
        This is a combinatorial assignment: each task to one agent.
        For small instances, we can brute force. For large, use Hungarian algorithm.
        
        Returns: (allocation, total_welfare)
        allocation[task_j] = agent_i who does it
        """
        
        # Brute force approach for small problems
        tasks = list(range(self.num_tasks))
        agents = list(range(self.num_agents))
        
        best_allocation = {}
        best_welfare = -float('inf')
        
        # Try all possible assignments
        def try_allocation(task_idx, current_allocation, current_welfare):
            nonlocal best_allocation, best_welfare
            
            if task_idx == self.num_tasks:
                if current_welfare > best_welfare:
                    best_welfare = current_welfare
                    best_allocation = current_allocation.copy()
                return
            
            # Task task_idx can be assigned to any agent
            for agent in agents:
                allocation = current_allocation.copy()
                allocation[task_idx] = agent
                val = valuations[agent][task_idx]
                try_allocation(task_idx + 1, allocation, current_welfare + val)
        
        try_allocation(0, {}, 0)
        
        return best_allocation, best_welfare
    
    def compute_vcg_payment(self, 
                            valuations: Dict[int, Dict[int, float]],
                            allocation: Dict[int, int]) -> Dict[int, float]:
        """
        Compute VCG payments (Clarke tax).
        
        Payment for agent i = externality i imposes on others
        = (welfare without i) - (welfare with i, excluding own payoff)
        """
        
        agents = list(range(self.num_agents))
        payments = {}
        
        # Optimal allocation & welfare (with all agents)
        optimal_alloc_all, welfare_all = self.compute_optimal_allocation(valuations)
        
        for agent_i in agents:
            # Compute optimal allocation WITHOUT agent i
            valuations_without_i = {
                a: valuations[a].copy() 
                for a in agents if a != agent_i
            }
            
            optimal_alloc_without_i, welfare_without_i = self.compute_optimal_allocation(
                valuations_without_i
            )
            
            # Agent i's valuation in the (original) optimal allocation
            valuation_i = 0
            for task_j, agent_assigned in optimal_alloc_all.items():
                if agent_assigned == agent_i:
                    valuation_i += valuations[agent_i][task_j]
            
            # Welfare from others' perspective (total - agent i's gain)
            welfare_others_with_i = welfare_all - valuation_i
            
            # Clarke tax: what others would get without you
            clarke_tax = welfare_without_i - welfare_others_with_i
            
            # VCG payment: agent pays their externality
            payments[agent_i] = clarke_tax
        
        return payments
    
    def verify_incentive_compatibility(self,
                                      valuations: Dict[int, Dict[int, float]],
                                      allocation: Dict[int, int],
                                      payments: Dict[int, float]) -> bool:
        """
        Check if truth-telling is incentive-compatible.
        
        For each agent, check if truth-telling gives higher payoff than deviating.
        """
        
        print("\n🔍 Verifying Incentive Compatibility:")
        all_ic = True
        
        for agent_i in range(self.num_agents):
            # Payoff from truthful reporting
            truthful_payoff = 0
            for task_j, agent_assigned in allocation.items():
                if agent_assigned == agent_i:
                    truthful_payoff += valuations[agent_i][task_j]
            
            truthful_payoff -= payments[agent_i]  # Pay VCG payment
            
            print(f"  Agent {agent_i}:")
            print(f"    Truthful payoff: {truthful_payoff:.2f}")
            
            # Check: could agent lie to improve?
            # (Full check would require testing all possible misreports)
            # For now, just print truthful payoff
            
            if truthful_payoff < 0:  # Bad sign if negative
                all_ic = False
        
        return all_ic


# ============================================================================
# EXAMPLE 2: Shapley Value Computation
# ============================================================================

def compute_shapley_value(agents: List[int], characteristic_func: Callable) -> Dict[int, float]:
    """
    Compute Shapley value for each agent.
    
    Characteristic function: v(S) = value of coalition S
    
    Shapley_i = average marginal contribution across all coalition orderings
    """
    
    n = len(agents)
    n_shapley = {}
    
    for agent_i in agents:
        marginal_contributions = []
        
        # Consider all subsets of agents (excluding agent_i)
        other_agents = [a for a in agents if a != agent_i]
        
        # For each subset S of other agents, compute marginal contribution
        for r in range(len(other_agents) + 1):
            for subset in combinations(other_agents, r):
                subset = set(subset)
                
                # Marginal contribution: v(S ∪ {i}) - v(S)
                coalition_without = coalition_with = subset
                value_without = characteristic_func(sorted(list(coalition_without)))
                
                coalition_with = subset | {agent_i}
                value_with = characteristic_func(sorted(list(coalition_with)))
                
                marginal_contrib = value_with - value_without
                
                # Weight by the number of orderings that induce this marginal contribution
                weight = np.math.factorial(len(subset)) * np.math.factorial(n - len(subset) - 1) / np.math.factorial(n)
                
                marginal_contributions.append(marginal_contrib * weight)
        
        n_shapley[agent_i] = sum(marginal_contributions)
    
    return n_shapley


# ============================================================================
# EXAMPLE 3: Multi-Robot Task Allocation (VCG Example)
# ============================================================================

def multi_robot_task_allocation_example():
    """
    Concrete example: 3 robots, 3 tasks.
    
    Valuations: (how much robot_i values doing task_j)
    Robot 0: fast but expensive (high efficiency)
    Robot 1: medium (medium efficiency)
    Robot 2: slow but cheap (lower efficiency)
    """
    
    # Valuations: [robot][task] -> value (efficiency score)
    valuations = {
        0: {0: 10, 1: 12, 2: 8},    # Robot 0 (fast): high value
        1: {0: 7, 1: 8, 2: 9},      # Robot 1 (medium): medium value
        2: {0: 5, 1: 4, 2: 6}       # Robot 2 (slow): lower value
    }
    
    vcg = VCGMechanism(num_agents=3, num_tasks=3)
    
    # Compute optimal allocation
    allocation, welfare = vcg.compute_optimal_allocation(valuations)
    
    print("\n" + "="*60)
    print("EXAMPLE 3: Multi-Robot Task Allocation with VCG")
    print("="*60)
    
    print(f"\nValuations:")
    print("        Task 0  Task 1  Task 2")
    for robot in range(3):
        print(f"Robot {robot}:  {valuations[robot][0]:3d}     {valuations[robot][1]:3d}     {valuations[robot][2]:3d}")
    
    print(f"\nOptimal Allocation (Maximizes Total Welfare = {welfare}):")
    for task, robot in allocation.items():
        print(f"  Task {task} → Robot {robot} (value: {valuations[robot][task]})")
    
    # Compute VCG payments
    payments = vcg.compute_vcg_payment(valuations, allocation)
    
    print(f"\nVCG Payments (Clarke Tax):")
    for robot, payment in payments.items():
        print(f"  Robot {robot}: {payment:.2f}")
    
    # Check IC
    vcg.verify_incentive_compatibility(valuations, allocation, payments)
    
    # Payoffs for each robot
    print(f"\nFinal Payoffs (Value - Payment):")
    total_payoff = 0
    for robot in range(3):
        value = sum([valuations[robot][task] for task, assignee in allocation.items() if assignee == robot])
        payment = payments[robot]
        payoff = value - payment
        total_payoff += payoff
        print(f"  Robot {robot}: {value} - {payment:.2f} = {payoff:.2f}")
    
    print(f"\nTotal Welfare Distributed: {total_payoff:.2f} (should equal {welfare})")


# ============================================================================
# EXAMPLE 4: Shapley Value for Feature Attribution (SHAP)
# ============================================================================

def feature_attribution_with_shapley():
    """
    Example: Black-box model prediction.
    Use Shapley values to attribute prediction to each feature.
    
    Model: Simple linear-ish classifier
    Features: [age, income, credit_score]
    Prediction: loan approval (0 or 1)
    """
    
    # Simple characteristic function for ML model
    # v(S) = model's output using only features in S
    
    def model_predict(features_subset):
        """
        Simplified model: if enough features present, output high.
        """
        if len(features_subset) == 0:
            return 0.5  # Base case
        
        # Simulate: different feature subsets give different predictions
        feature_importance = {0: 4, 1: 3, 2: 2}  # Feature importance
        
        total_importance = sum(feature_importance[f] for f in features_subset)
        prediction = 0.5 + (total_importance / 10)  # Scale to [0.5, 1.5]
        return min(1.0, prediction)
    
    features = [0, 1, 2]  # age, income, credit_score
    
    print("\n" + "="*60)
    print("EXAMPLE 4: Feature Attribution with Shapley (SHAP)")
    print("="*60)
    
    # Compute Shapley values
    shapley_values = compute_shapley_value(features, model_predict)
    
    # Normalize
    total_shapley = sum(shapley_values.values())
    shapley_normalized = {k: (v / (total_shapley + 1e-10)) * 100 for k, v in shapley_values.items()}
    
    feature_names = ['Age', 'Income', 'Credit Score']
    
    print(f"\nModel Prediction (all features): {model_predict(features):.3f}")
    print(f"\nShapley Values (Feature Importance):")
    
    for feature_idx, name in enumerate(feature_names):
        print(f"  {name}: {shapley_values[feature_idx]:.4f} ({shapley_normalized[feature_idx]:.1f}%)")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(8, 5))
    
    importance = [shapley_normalized[i] for i in features]
    bars = ax.barh(feature_names, importance, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    
    ax.set_xlabel('Importance %')
    ax.set_title('Feature Attribution via Shapley Values (SHAP)')
    ax.set_xlim(0, 100)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, importance)):
        ax.text(val + 2, i, f'{val:.1f}%', va='center')
    
    return fig


# ============================================================================
# EXAMPLE 5: Signaling Game (Incomplete Information)
# ============================================================================

class SignalingGame:
    """
    Signal game: Robot reports "all systems normal" or "fault detected".
    
    Sender (Robot):
      - Type: FUNCTIONING or FAULTY (robot knows)
      - Action: Send signal NORMAL or FAULT
    
    Receiver (Fleet Manager):
      - Observes signal
      - Action: REPAIR_NOW or WAIT
    
    Payoffs depend on true type and receiver action.
    """
    
    # Payoffs: [sender_type][sender_signal][receiver_action]
    # Functioning robot prefers to not be repaired (waste of time)
    # Faulty robot prefers to be repaired (fixes issue)
    
    def __init__(self):
        self.type_prob = 0.7  # 70% chance robot is functioning
    
    def get_payoff(self, true_type, signal, receiver_action):
        """
        true_type: 'F' (functioning) or 'B' (broken)
        signal: 'N' (normal) or 'F' (fault)
        receiver_action: 'R' (repair) or 'W' (wait)
        """
        
        # Sender payoffs
        sender_payoffs = {
            ('F', 'N', 'W'): (10, 10),   # Functioning, signals normal, manager waits → good
            ('F', 'N', 'R'): (2, 2),     # Functioning, signals normal, manager repairs → bad (waste)
            ('F', 'F', 'R'): (1, 1),     # Functioning, signals fault, manager repairs → bad (flagged as faulty)
            ('F', 'F', 'W'): (5, 5),     # Functioning, signals fault, manager waits → okay
            
            ('B', 'N', 'W'): (1, 1),     # Broken, signals normal, manager waits → bad (still broken)
            ('B', 'N', 'R'): (8, 8),     # Broken, signals normal, manager repairs → good (fixed)
            ('B', 'F', 'R'): (9, 9),     # Broken, signals fault, manager repairs → best
            ('B', 'F', 'W'): (2, 2),     # Broken, signals fault, manager waits → bad (still broken)
        }
        
        if (true_type, signal, receiver_action) in sender_payoffs:
            return sender_payoffs[(true_type, signal, receiver_action)]
        return (0, 0)
    
    def find_pooling_equilibrium(self):
        """
        Pooling where all types send the same signal.
        """
        print("\n" + "="*60)
        print("EXAMPLE 5: Signaling Game (Incomplete Information)")
        print("="*60)
        
        print("\nPooling Equilibrium Analysis:")
        print("Case 1: All signal NORMAL (truth-telling for functioning, lying for faulty)")
        
        # If everyone signals N, manager infers: prob(F)=0.7, prob(B)=0.3
        # Manager's expected payoff from REPAIR: 0.7 * 2 + 0.3 * 8 = 4.0
        # Manager's expected payoff from WAIT: 0.7 * 10 + 0.3 * 1 = 7.3
        
        prob_f = 0.7
        prob_b = 0.3
        
        exp_repair = prob_f * 2 + prob_b * 8  # Manager's payoff if repairs
        exp_wait = prob_f * 10 + prob_b * 1  # Manager's payoff if waits
        
        print(f"\nIf all signal NORMAL:")
        print(f"  Manager's belief: P(Functioning) = {prob_f}, P(Broken) = {prob_b}")
        print(f"  Manager's payoff from REPAIR: {exp_repair:.2f}")
        print(f"  Manager's payoff from WAIT: {exp_wait:.2f}")
        print(f"  Manager chooses: {'WAIT' if exp_wait > exp_repair else 'REPAIR'}")
        
        manager_action = 'W' if exp_wait > exp_repair else 'R'
        
        print(f"\nPayoffs for robots (signal N, manager acts {manager_action}):")
        print(f"  Functioning robot: {self.get_payoff('F', 'N', manager_action)[0]}")
        print(f"  Broken robot: {self.get_payoff('B', 'N', manager_action)[0]}")
        
        return manager_action


# ============================================================================
# MAIN: Run Everything
# ============================================================================

def main():
    print("=" * 80)
    print("HOUR 4: MECHANISM DESIGN")
    print("=" * 80)
    
    # Example 1: Multi-Robot Task Allocation
    multi_robot_task_allocation_example()
    
    # Example 2: Shapley Value & Feature Attribution
    fig = feature_attribution_with_shapley()
    fig.savefig('shapley_feature_importance.png', dpi=150, bbox_inches='tight')
    print("\nSaved to: shapley_feature_importance.png")
    plt.close()
    
    # Example 3: Signaling Game
    sig_game = SignalingGame()
    sig_game.find_pooling_equilibrium()
    
    print("\n" + "=" * 80)
    print("✅ HOUR 4 Complete!")
    print("=" * 80)
    print("\n📚 Key Insights:")
    print("  1. VCG mechanism guarantees truth-telling (dominant strategy)")
    print("  2. Shapley values fairly attribute contributions")
    print("  3. Incomplete information games have pooling/separating equilibria")
    print("  4. Reward design must be incentive-compatible")
    print("  5. Mechanism design is the  reverse of game theory")


if __name__ == '__main__':
    main()
