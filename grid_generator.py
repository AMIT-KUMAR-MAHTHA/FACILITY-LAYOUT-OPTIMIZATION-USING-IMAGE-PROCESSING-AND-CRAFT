"""
grid_generator.py
-----------------
Converts a binary pixel map (output of ImageProcessor) into a coarser
grid suitable for equipment placement.

Grid cell values
----------------
  0  →  blocked  (majority of pixels in that cell are 0)
  1  →  free     (majority of pixels in that cell are 1)
"""

import numpy as np
from typing import Tuple


class GridGenerator:
    """
    Aggregates a high-resolution binary pixel map into a grid.

    Parameters
    ----------
    cell_size : int
        Each grid cell is (cell_size × cell_size) pixels.
        Smaller values → finer grid; larger values → coarser grid.
    free_threshold : float
        Fraction of pixels in a cell that must be free for the cell
        to be classified as free (0 = any free pixel suffices,
        1 = every pixel must be free).
    """

    def __init__(self, cell_size: int = 20, free_threshold: float = 0.7):
        if cell_size < 1:
            raise ValueError("cell_size must be ≥ 1.")
        if not 0.0 <= free_threshold <= 1.0:
            raise ValueError("free_threshold must be in [0, 1].")

        self.cell_size      = cell_size
        self.free_threshold = free_threshold
        self._grid:  np.ndarray | None = None  # 2-D int8 array
        self._rows:  int | None = None
        self._cols:  int | None = None

    # ---------------------------------------------------------------- #
    # Public interface                                                  #
    # ---------------------------------------------------------------- #

    def generate(self, binary_map: np.ndarray) -> np.ndarray:
        """
        Convert a binary pixel map into a grid.

        Parameters
        ----------
        binary_map : np.ndarray, shape (H, W), dtype uint8
            Pixel-level occupancy map from ImageProcessor.

        Returns
        -------
        grid : np.ndarray, shape (rows, cols), dtype int8
            0 = blocked, 1 = free.
        """
        H, W = binary_map.shape
        self._rows = H // self.cell_size
        self._cols = W // self.cell_size

        if self._rows == 0 or self._cols == 0:
            raise ValueError(
                f"cell_size={self.cell_size} is too large for the image "
                f"({W}×{H} px).  Choose a smaller value."
            )

        grid = np.zeros((self._rows, self._cols), dtype=np.int8)

        for r in range(self._rows):
            for c in range(self._cols):
                patch = binary_map[
                    r * self.cell_size : (r + 1) * self.cell_size,
                    c * self.cell_size : (c + 1) * self.cell_size,
                ]
                if patch.mean() >= self.free_threshold:
                    grid[r, c] = 1

        self._grid = grid
        free_cells  = int(grid.sum())
        total_cells = self._rows * self._cols
        print(
            f"[GridGenerator] Grid: {self._cols} cols × {self._rows} rows | "
            f"cell={self.cell_size}px | "
            f"free={free_cells}/{total_cells} "
            f"({100 * free_cells / total_cells:.1f}%)"
        )
        return grid.copy()

    @property
    def grid(self) -> np.ndarray | None:
        """Return the generated grid (or None if not generated yet)."""
        return self._grid.copy() if self._grid is not None else None

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (rows, cols) of the grid."""
        if self._grid is None:
            raise RuntimeError("Call generate() first.")
        return self._rows, self._cols

    # ---------------------------------------------------------------- #
    # Helpers                                                           #
    # ---------------------------------------------------------------- #

    def is_free(self, row: int, col: int) -> bool:
        """Return True if a single cell is within bounds and free."""
        if self._grid is None:
            raise RuntimeError("Call generate() first.")
        if 0 <= row < self._rows and 0 <= col < self._cols:
            return self._grid[row, col] == 1
        return False

    def region_is_free(
        self,
        top_row: int,
        top_col: int,
        height:  int,
        width:   int,
        occupied: set | None = None,
    ) -> bool:
        """
        Return True if every cell in the axis-aligned bounding box
        [top_row : top_row+height, top_col : top_col+width] is free
        AND not in the *occupied* set of (row, col) tuples.

        Parameters
        ----------
        occupied : set of (row, col) already taken by placed equipment
                   (excluding the equipment being tested).
        """
        if self._grid is None:
            raise RuntimeError("Call generate() first.")

        occupied = occupied or set()

        for dr in range(height):
            for dc in range(width):
                r, c = top_row + dr, top_col + dc
                if not self.is_free(r, c):
                    return False
                if (r, c) in occupied:
                    return False
        return True

    def all_free_cells(self) -> list:
        """Return a list of all free (row, col) pairs."""
        if self._grid is None:
            raise RuntimeError("Call generate() first.")
        return [
            (r, c)
            for r in range(self._rows)
            for c in range(self._cols)
            if self._grid[r, c] == 1
        ]

    def print_ascii(self, max_cols: int = 80) -> None:
        """Pretty-print the grid as ASCII art (useful for debugging)."""
        if self._grid is None:
            print("[GridGenerator] No grid generated yet.")
            return
        step = max(1, self._cols // max_cols)
        for r in range(self._rows):
            row_str = "".join(
                "." if self._grid[r, c] == 1 else "#"
                for c in range(0, self._cols, step)
            )
            print(row_str)
