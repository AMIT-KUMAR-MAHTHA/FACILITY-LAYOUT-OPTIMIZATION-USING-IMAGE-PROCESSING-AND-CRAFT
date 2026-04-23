"""
craft_algorithm.py
------------------
Simplified CRAFT (Computerised Relative Allocation of Facilities
Technique) algorithm.

Strategy
--------
  In each iteration, exhaustively evaluate all pairwise swaps of
  non-fixed equipment.  Accept the single best improving swap, then
  repeat until no swap reduces the total cost.

Reference
---------
  Armour & Buffa (1963).  "A Heuristic Algorithm and Simulation
  Approach to Relative Location of Facilities."
  Management Science, 9(2), 294-309.
"""

import copy
import time
from typing import List, Optional, Tuple

from layout_engine import LayoutEngine
from equipment import Equipment


class CRAFTOptimizer:
    """
    CRAFT-style layout optimizer.

    Parameters
    ----------
    engine          : LayoutEngine  – initialized with equipment + grid
    max_iterations  : int           – hard stop on number of CRAFT passes
    allow_rotation  : bool          – permit rotation during swaps
    verbose         : bool          – print per-iteration logs
    """

    def __init__(
        self,
        engine:         LayoutEngine,
        max_iterations: int  = 200,
        allow_rotation: bool = True,
        verbose:        bool = True,
    ):
        self.engine          = engine
        self.max_iterations  = max_iterations
        self.allow_rotation  = allow_rotation
        self.verbose         = verbose

        # History for analysis / plotting
        self.cost_history:     List[float] = []
        self.swap_history:     List[Tuple[str, str]] = []
        self.best_cost:        float = float("inf")
        self.best_snapshot:    Optional[List[Equipment]] = None
        self.initial_cost:     float = 0.0

    # ---------------------------------------------------------------- #
    # Main optimisation loop                                            #
    # ---------------------------------------------------------------- #

    def optimise(self) -> float:
        """
        Run the CRAFT algorithm.

        Returns
        -------
        final_cost : float  – total cost of the optimised layout.
        """
        self.initial_cost = self.engine.total_cost()
        self.best_cost    = self.initial_cost
        self.best_snapshot = self.engine.snapshot()

        self.cost_history  = [self.initial_cost]
        self.swap_history  = []

        print("=" * 60)
        print("CRAFT Algorithm  –  Starting Optimisation")
        print(f"  Equipment count : {self.engine.n}")
        print(f"  Allow rotation  : {self.allow_rotation}")
        print(f"  Max iterations  : {self.max_iterations}")
        print(f"  Initial cost    : {self.initial_cost:.2f}")
        print("=" * 60)

        t_start = time.perf_counter()
        improved = True
        iteration = 0

        while improved and iteration < self.max_iterations:
            iteration += 1
            improved, swap_info, new_cost = self._single_pass()

            self.cost_history.append(self.engine.total_cost())

            if improved:
                self.swap_history.append(swap_info)
                name_i, name_j = swap_info
                pct = 100 * (self.initial_cost - new_cost) / self.initial_cost
                if self.verbose:
                    print(
                        f"  Iter {iteration:>3}  |  "
                        f"Swapped: {name_i:<22} ↔ {name_j:<22}  |  "
                        f"Cost: {new_cost:>9.2f}  |  "
                        f"Improvement so far: {pct:.2f}%"
                    )
                # Update best
                if new_cost < self.best_cost:
                    self.best_cost     = new_cost
                    self.best_snapshot = self.engine.snapshot()
            else:
                if self.verbose:
                    print(f"  Iter {iteration:>3}  |  No improving swap found.  "
                          f"Stopping.")

        # Restore absolute best layout found
        self.engine.restore(self.best_snapshot)

        elapsed = time.perf_counter() - t_start
        final_cost  = self.best_cost
        improvement = 100 * (self.initial_cost - final_cost) / max(self.initial_cost, 1e-9)

        print()
        print("=" * 60)
        print("CRAFT Optimisation Complete")
        print(f"  Iterations run  : {iteration}")
        print(f"  Elapsed time    : {elapsed:.2f}s")
        print(f"  Initial cost    : {self.initial_cost:.4f}")
        print(f"  Final cost      : {final_cost:.4f}")
        print(f"  Improvement     : {improvement:.2f}%")
        print("=" * 60)

        return final_cost

    # ---------------------------------------------------------------- #
    # Single pass: evaluate all pairs, accept the best improving swap  #
    # ---------------------------------------------------------------- #

    def _single_pass(self) -> Tuple[bool, Tuple[str, str], float]:
        """
        Evaluate every non-fixed pair.  Accept the single swap that
        produces the greatest cost reduction.

        Returns
        -------
        (improved, (name_i, name_j), new_cost)
        """
        n            = self.engine.n
        current_cost = self.engine.total_cost()
        best_delta   = 0.0       # only accept negative deltas (cost reduction)
        best_pair    = (-1, -1)
        best_cost_after = current_cost

        for i in range(n):
            for j in range(i + 1, n):
                eq_i = self.engine.equipment[i]
                eq_j = self.engine.equipment[j]

                if eq_i.fixed or eq_j.fixed:
                    continue
                if eq_i.position is None or eq_j.position is None:
                    continue

                # Save state before tentative swap
                snap = self.engine.snapshot()

                new_cost = self.engine.try_swap_positions(
                    i, j, allow_rotation=self.allow_rotation
                )

                # Restore state (we're just evaluating here)
                self.engine.restore(snap)

                if new_cost is None:
                    continue   # geometrically invalid swap

                delta = new_cost - current_cost
                if delta < best_delta:
                    best_delta      = delta
                    best_pair       = (i, j)
                    best_cost_after = new_cost

        if best_pair == (-1, -1):
            return False, ("", ""), current_cost

        # Apply the best swap
        i, j = best_pair
        self.engine.try_swap_positions(i, j, allow_rotation=self.allow_rotation)

        name_i = self.engine.equipment[i].name
        name_j = self.engine.equipment[j].name

        return True, (name_i, name_j), best_cost_after

    # ---------------------------------------------------------------- #
    # Reporting helpers                                                 #
    # ---------------------------------------------------------------- #

    def summary(self) -> dict:
        """Return a dict with optimisation results for external use."""
        improvement = 100 * (self.initial_cost - self.best_cost) / max(
            self.initial_cost, 1e-9
        )
        return {
            "initial_cost":   self.initial_cost,
            "final_cost":     self.best_cost,
            "improvement_pct": improvement,
            "n_swaps":        len(self.swap_history),
            "cost_history":   self.cost_history,
            "swap_history":   self.swap_history,
        }
