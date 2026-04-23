"""
layout_engine.py
----------------
Handles:
  • Initial random placement of equipment blocks in the grid
  • Placement validation (bounds, obstacle, overlap checks)
  • Cost function: Total Cost = Σ Σ flow_ij × manhattan_distance(i, j)
  • Utility functions shared by the CRAFT algorithm
"""

import random
import copy
import numpy as np
from typing import List, Optional, Tuple, Set

from equipment import Equipment
from grid_generator import GridGenerator


class LayoutEngine:
    """
    Manages the placement of equipment within a grid.

    Parameters
    ----------
    grid_gen  : GridGenerator  – already populated grid
    equipment : List[Equipment] – equipment items to place
    flow      : np.ndarray     – symmetric flow matrix (n×n)
    seed      : int            – random seed for reproducibility
    """

    def __init__(
        self,
        grid_gen:  GridGenerator,
        equipment: List[Equipment],
        flow:      np.ndarray,
        seed:      int = 42,
    ):
        self.grid_gen  = grid_gen
        self.equipment = equipment
        self.flow      = flow
        self.n         = len(equipment)
        self.rows, self.cols = grid_gen.shape

        assert flow.shape == (self.n, self.n), (
            f"Flow matrix {flow.shape} doesn't match equipment count {self.n}."
        )

        random.seed(seed)
        np.random.seed(seed)

    # ---------------------------------------------------------------- #
    # Occupied cells helper                                             #
    # ---------------------------------------------------------------- #

    def _occupied_cells(
        self,
        equipment_list: List[Equipment],
        exclude_idx: Optional[int] = None,
    ) -> Set[Tuple[int, int]]:
        """
        Return the set of (row, col) cells occupied by all placed equipment,
        optionally excluding one item (by index).
        """
        occupied: Set[Tuple[int, int]] = set()
        for idx, eq in enumerate(equipment_list):
            if idx == exclude_idx:
                continue
            if eq.position is not None:
                occupied.update(eq.cells())
        return occupied

    # ---------------------------------------------------------------- #
    # Placement validation                                              #
    # ---------------------------------------------------------------- #

    def is_valid_placement(
        self,
        eq:            Equipment,
        row:           int,
        col:           int,
        equipment_list: List[Equipment],
        exclude_idx:   Optional[int] = None,
    ) -> bool:
        """
        Return True if placing *eq* at (row, col) is valid:
          1. Fully within grid bounds
          2. Every required cell is free (not an obstacle)
          3. No overlap with other placed equipment
        """
        # 1. Bounds check
        if (row + eq.effective_height > self.rows or
                col + eq.effective_width > self.cols):
            return False

        # 2 & 3. Grid free + no overlap
        occupied = self._occupied_cells(equipment_list, exclude_idx=exclude_idx)
        return self.grid_gen.region_is_free(
            row, col,
            eq.effective_height,
            eq.effective_width,
            occupied=occupied,
        )

    # ---------------------------------------------------------------- #
    # Initial placement                                                 #
    # ---------------------------------------------------------------- #

    def place_randomly(self, max_attempts: int = 10_000) -> bool:
        """
        Randomly place all (non-fixed) equipment in valid grid locations.
        Fixed equipment must already have a valid position set.

        Returns True if all items were placed successfully.
        """
        # Reset non-fixed positions
        for eq in self.equipment:
            if not eq.fixed:
                eq.position = None
                eq.rotated  = False

        # Validate pre-placed fixed items
        for eq in self.equipment:
            if eq.fixed and eq.position is None:
                raise ValueError(
                    f"Equipment '{eq.name}' is marked fixed but has no position."
                )

        # Place non-fixed items one by one
        for idx, eq in enumerate(self.equipment):
            if eq.fixed:
                continue

            placed = False
            attempts = 0

            # Try both orientations
            orientations = [False, True]  # False=normal, True=rotated
            random.shuffle(orientations)

            while not placed and attempts < max_attempts:
                attempts += 1
                # Pick a random rotation
                eq.rotated = random.choice(orientations)

                # Pick a random top-left corner
                max_r = self.rows - eq.effective_height
                max_c = self.cols - eq.effective_width
                if max_r < 0 or max_c < 0:
                    continue

                row = random.randint(0, max_r)
                col = random.randint(0, max_c)

                if self.is_valid_placement(eq, row, col, self.equipment,
                                           exclude_idx=idx):
                    eq.position = (row, col)
                    placed = True

            if not placed:
                print(f"[LayoutEngine] WARNING: Could not place '{eq.name}' "
                      f"after {max_attempts} attempts.")
                return False

        print("[LayoutEngine] All equipment placed successfully.")
        return True

    # ---------------------------------------------------------------- #
    # Cost function                                                     #
    # ---------------------------------------------------------------- #

    def manhattan_distance(self, i: int, j: int) -> float:
        """
        Manhattan distance between centroids of equipment i and j.
        Returns 0 if either is unplaced.
        """
        ci = self.equipment[i].centroid()
        cj = self.equipment[j].centroid()
        if ci is None or cj is None:
            return 0.0
        return abs(ci[0] - cj[0]) + abs(ci[1] - cj[1])

    def total_cost(
        self,
        equipment_list: Optional[List[Equipment]] = None,
    ) -> float:
        """
        Compute total material-handling cost for the given layout.

        Cost = Σ_{i<j}  flow[i,j] × manhattan_distance(i,j)

        Parameters
        ----------
        equipment_list : override the engine's equipment list (used by
                         CRAFT when evaluating trial swaps).
        """
        items = equipment_list if equipment_list is not None else self.equipment
        cost = 0.0
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                ci = items[i].centroid()
                cj = items[j].centroid()
                if ci is None or cj is None:
                    continue
                dist = abs(ci[0] - cj[0]) + abs(ci[1] - cj[1])
                cost += self.flow[i, j] * dist
        return cost

    # ---------------------------------------------------------------- #
    # Layout snapshot / restore                                         #
    # ---------------------------------------------------------------- #

    def snapshot(self) -> List[Equipment]:
        """Deep-copy the current equipment list (positions + rotations)."""
        return copy.deepcopy(self.equipment)

    def restore(self, snapshot: List[Equipment]) -> None:
        """Restore equipment positions from a snapshot."""
        for eq, snap in zip(self.equipment, snapshot):
            eq.position = snap.position
            eq.rotated  = snap.rotated

    # ---------------------------------------------------------------- #
    # Swap helper                                                       #
    # ---------------------------------------------------------------- #

    def try_swap_positions(
        self,
        i: int,
        j: int,
        allow_rotation: bool = True,
    ) -> Optional[float]:
        """
        Attempt to swap positions (and optionally rotations) of equipment
        at indices *i* and *j*.

        Returns the new total cost if the swap is geometrically valid,
        or None if the swap is invalid (e.g., equipment doesn't fit).

        The engine's equipment list is modified in-place; call
        restore() with a snapshot to undo.
        """
        eq_i = self.equipment[i]
        eq_j = self.equipment[j]

        # Cannot move fixed equipment
        if eq_i.fixed or eq_j.fixed:
            return None

        pos_i, rot_i = eq_i.position, eq_i.rotated
        pos_j, rot_j = eq_j.position, eq_j.rotated

        if pos_i is None or pos_j is None:
            return None

        # Try up to 4 rotation combinations
        combos = [(rot_i, rot_j)]
        if allow_rotation:
            combos += [(not rot_i, rot_j),
                       (rot_i, not rot_j),
                       (not rot_i, not rot_j)]

        for new_rot_i, new_rot_j in combos:
            eq_i.rotated = new_rot_j   # i gets j's slot
            eq_j.rotated = new_rot_i   # j gets i's slot

            eq_i.position = None
            eq_j.position = None

            # Check if j fits at i's original position
            r_i, c_i = pos_i
            r_j, c_j = pos_j

            occupied_without_both = self._occupied_cells(
                self.equipment, exclude_idx=i
            ) - set(eq_j.cells())  # eq_j is still "removed"

            valid_ji = self.grid_gen.region_is_free(
                r_i, c_i,
                eq_j.effective_height,
                eq_j.effective_width,
                occupied=self._occupied_cells(self.equipment,
                                              exclude_idx=i),
            )
            eq_j.position = (r_i, c_i)

            valid_ij = self.grid_gen.region_is_free(
                r_j, c_j,
                eq_i.effective_height,
                eq_i.effective_width,
                occupied=self._occupied_cells(self.equipment,
                                              exclude_idx=j),
            )
            eq_i.position = (r_j, c_j)

            if valid_ji and valid_ij:
                return self.total_cost()

            # Undo this combination attempt
            eq_i.position = None
            eq_j.position = None

        # Restore original state
        eq_i.position, eq_i.rotated = pos_i, rot_i
        eq_j.position, eq_j.rotated = pos_j, rot_j
        return None

    # ---------------------------------------------------------------- #
    # Summary                                                           #
    # ---------------------------------------------------------------- #

    def print_layout(self) -> None:
        """Print a concise summary of all equipment positions."""
        print("\n--- Current Layout ---")
        for eq in self.equipment:
            fixed_tag = " [FIXED]" if eq.fixed else ""
            print(f"  {eq.name:<22} {str(eq.position):<14} "
                  f"{'rotated' if eq.rotated else 'normal':<8}{fixed_tag}")
        print(f"  Total cost: {self.total_cost():.2f}\n")
