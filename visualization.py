"""
visualization.py
----------------
All matplotlib-based visualisation routines for the facility layout system.

Provides
--------
  • draw_layout()         – draw one layout (grid + equipment blocks)
  • compare_layouts()     – side-by-side before/after comparison
  • plot_cost_history()   – convergence curve of the CRAFT algorithm
  • highlight_moved()     – overlay showing which equipment moved
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from typing import List, Optional, Tuple

from equipment import Equipment


# ------------------------------------------------------------------ #
# Internal helpers                                                    #
# ------------------------------------------------------------------ #

def _draw_grid_background(ax, grid: np.ndarray) -> None:
    """Render the binary grid as a background heat-map."""
    rows, cols = grid.shape
    # Custom 2-colour map: obstacle=dark-grey, free=off-white
    cmap = ListedColormap(["#2b2b2b", "#f5f5f0"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1,
              origin="upper", aspect="auto",
              interpolation="nearest")
    # Light grid lines
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.25, alpha=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)


def _draw_equipment(
    ax,
    equipment: List[Equipment],
    highlight_names: Optional[List[str]] = None,
    alpha: float = 0.80,
) -> None:
    """Draw coloured rectangles for each placed equipment item."""
    highlight_names = highlight_names or []

    for eq in equipment:
        if eq.position is None:
            continue

        r, c   = eq.position
        h      = eq.effective_height
        w      = eq.effective_width
        colour = eq.color
        border = "#FF4500" if eq.name in highlight_names else "#333333"
        lw     = 2.5 if eq.name in highlight_names else 1.0

        rect = mpatches.FancyBboxPatch(
            (c - 0.45, r - 0.45),
            w - 0.10, h - 0.10,
            boxstyle="round,pad=0.05",
            linewidth=lw,
            edgecolor=border,
            facecolor=colour,
            alpha=alpha,
        )
        ax.add_patch(rect)

        # Label (centred in the rectangle)
        cx = c + (w - 1) / 2
        cy = r + (h - 1) / 2

        # Shrink font for small blocks
        font_size = min(8, max(5, int(w * h * 0.8)))

        # Wrap long names
        label = eq.name
        if len(label) > 10 and " " in label:
            parts = label.split(" ")
            mid   = len(parts) // 2
            label = "\n".join([" ".join(parts[:mid]), " ".join(parts[mid:])])

        ax.text(
            cx, cy, label,
            ha="center", va="center",
            fontsize=font_size,
            fontweight="bold",
            color="#111111",
            wrap=True,
            clip_on=True,
        )

        # Rotation indicator
        if eq.rotated:
            ax.text(c + w - 0.55, r + 0.55, "↺",
                    fontsize=7, color="#555555", ha="right", va="top")


# ------------------------------------------------------------------ #
# Public drawing functions                                            #
# ------------------------------------------------------------------ #

def draw_layout(
    grid:       np.ndarray,
    equipment:  List[Equipment],
    title:      str = "Facility Layout",
    cost:       Optional[float] = None,
    ax:         Optional[plt.Axes] = None,
    highlight_names: Optional[List[str]] = None,
) -> plt.Axes:
    """
    Draw a single layout on *ax* (or create a new figure if ax is None).

    Returns the Axes object.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(10, 7))

    _draw_grid_background(ax, grid)
    _draw_equipment(ax, equipment, highlight_names=highlight_names)

    rows, cols = grid.shape
    subtitle = f"  [cost = {cost:.2f}]" if cost is not None else ""
    ax.set_title(title + subtitle, fontsize=13, fontweight="bold", pad=8)
    ax.set_xlabel(f"Grid columns  (0–{cols-1})", fontsize=9)
    ax.set_ylabel(f"Grid rows  (0–{rows-1})", fontsize=9)

    # Legend
    handles = [
        mpatches.Patch(facecolor=eq.color, edgecolor="#333333",
                       label=eq.name)
        for eq in equipment
    ]
    ax.legend(handles=handles, loc="upper right",
              fontsize=7, framealpha=0.85,
              title="Equipment", title_fontsize=8)

    if standalone:
        plt.tight_layout()
        plt.show()

    return ax


def compare_layouts(
    grid:        np.ndarray,
    initial_eq:  List[Equipment],
    optimised_eq: List[Equipment],
    initial_cost: float,
    final_cost:   float,
) -> plt.Figure:
    """
    Side-by-side comparison of initial and optimised layouts.
    Moved equipment is highlighted in both panels.

    Returns the Figure.
    """
    # Find which equipment changed position or rotation
    moved = []
    for eq_i, eq_o in zip(initial_eq, optimised_eq):
        if eq_i.position != eq_o.position or eq_i.rotated != eq_o.rotated:
            moved.append(eq_i.name)

    improvement = 100 * (initial_cost - final_cost) / max(initial_cost, 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle(
        f"CRAFT Layout Optimisation   |   "
        f"Cost: {initial_cost:.2f} → {final_cost:.2f}   "
        f"({improvement:.1f}% improvement)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    draw_layout(grid, initial_eq,
                title="Initial Layout",
                cost=initial_cost,
                ax=axes[0],
                highlight_names=moved)

    draw_layout(grid, optimised_eq,
                title="Optimised Layout",
                cost=final_cost,
                ax=axes[1],
                highlight_names=moved)

    # Annotation: list moved equipment
    if moved:
        moved_txt = "Moved: " + ", ".join(moved)
        fig.text(0.5, -0.01, moved_txt,
                 ha="center", fontsize=10,
                 color="#CC3300", style="italic")

    plt.tight_layout()
    return fig


def plot_cost_history(
    cost_history: List[float],
    swap_history: Optional[List[Tuple[str, str]]] = None,
) -> plt.Figure:
    """
    Plot the CRAFT convergence curve (cost vs. iteration).

    Returns the Figure.
    """
    fig, ax = plt.subplots(figsize=(9, 4))

    iters = list(range(len(cost_history)))
    ax.plot(iters, cost_history,
            marker="o", markersize=4,
            linewidth=2, color="#1565C0",
            label="Total cost")

    ax.fill_between(iters, cost_history,
                    alpha=0.12, color="#1565C0")

    # Mark swap events
    if swap_history:
        for idx, (ni, nj) in enumerate(swap_history, start=1):
            if idx < len(cost_history):
                ax.axvline(idx, color="#FF7043",
                           linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_xlabel("CRAFT Iteration", fontsize=11)
    ax.set_ylabel("Total Cost (flow × distance)", fontsize=11)
    ax.set_title("CRAFT Algorithm – Cost Convergence", fontsize=13,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10)

    initial = cost_history[0]
    final   = cost_history[-1]
    ax.annotate(f"Initial: {initial:.1f}",
                xy=(0, initial), xytext=(0.5, 0.92),
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="green"),
                color="green", fontsize=9)
    ax.annotate(f"Final: {final:.1f}",
                xy=(len(cost_history) - 1, final),
                xytext=(0.65, 0.15),
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="red"),
                color="red", fontsize=9)

    plt.tight_layout()
    return fig


def plot_flow_heatmap(
    flow:      np.ndarray,
    equipment: List[Equipment],
) -> plt.Figure:
    """
    Display the flow matrix as a colour-coded heat-map.
    """
    n = len(equipment)
    names = [eq.name for eq in equipment]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(flow, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_title("Flow Matrix (trips / day)", fontsize=12, fontweight="bold")

    # Annotate cells with values
    for i in range(n):
        for j in range(n):
            val = int(flow[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=8,
                        color="white" if flow[i, j] > flow.max() * 0.6
                        else "black")

    plt.colorbar(im, ax=ax, label="Flow volume")
    plt.tight_layout()
    return fig
