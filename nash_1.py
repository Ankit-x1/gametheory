import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def find_nash_equilibria(payoffs):
    n_rows = len(payoffs)
    n_cols = len(payoffs[0])
    nes = []
    for r in range(n_rows):
        for c in range(n_cols):
            row_payoff = payoffs[r][c][0]
            col_payoff = payoffs[r][c][1]

            row_best = max(payoffs[r2][c][0] for r2 in range(n_rows))
            col_best = max(payoffs[r][c2][1] for c2 in range(n_cols))

            if row_payoff == row_best and col_payoff == col_best:
                nes.append((r, c))
    return nes


def visualize_payoff_matrix(payoffs, nes):
    n_rows = len(payoffs)
    n_cols = len(payoffs[0])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for r in range(n_rows):
        for c in range(n_cols):
            ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="black", linewidth=1))
            pr, pc = payoffs[r][c]
            ax.text(
                c + 0.5,
                r + 0.5,
                f"({pr}, {pc})",
                ha="center",
                va="center",
                fontsize=12,
            )

    for r, c in nes:
        ax.add_patch(
            Rectangle((c, r), 1, 1, fill=False, edgecolor="green", linewidth=3)
        )

    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["C0", "C1"])
    ax.set_yticklabels(["R0", "R1"])
    ax.set_xlabel("Column player action")
    ax.set_ylabel("Row player action")
    ax.set_title("2x2 Payoff Matrix (NE highlighted)")
    plt.tight_layout()
    plt.show()


def main():
    # Example 2x2 game (Prisoner's Dilemma)
    payoffs = [
        [(3, 3), (0, 5)],
        [(5, 0), (1, 1)],
    ]

    nes = find_nash_equilibria(payoffs)
    print("Nash equilibria (row_action, col_action):", nes)
    visualize_payoff_matrix(payoffs, nes)


if __name__ == "__main__":
    main()
