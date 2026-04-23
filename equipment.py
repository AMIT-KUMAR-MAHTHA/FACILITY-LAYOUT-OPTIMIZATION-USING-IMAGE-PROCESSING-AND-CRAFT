"""
equipment.py
------------
Defines the Equipment class and sample equipment data for the facility layout system.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class Equipment:
    """
    Represents a single piece of equipment to be placed in the facility grid.

    Attributes:
        name        : Human-readable label (e.g., "CNC Machine")
        width       : Width in grid cells
        height      : Height in grid cells
        fixed       : If True, the equipment cannot be moved by CRAFT
        color       : Matplotlib colour string for visualisation
        position    : (row, col) of the top-left corner in the grid; None = unplaced
        rotated     : Whether the equipment is currently rotated 90°
    """
    name:     str
    width:    int
    height:   int
    fixed:    bool  = False
    color:    str   = "skyblue"
    position: Optional[Tuple[int, int]] = field(default=None, repr=False)
    rotated:  bool  = False

    # ------------------------------------------------------------------ #
    # Geometry helpers                                                     #
    # ------------------------------------------------------------------ #

    @property
    def effective_width(self) -> int:
        """Width after considering rotation."""
        return self.height if self.rotated else self.width

    @property
    def effective_height(self) -> int:
        """Height after considering rotation."""
        return self.width if self.rotated else self.height

    def centroid(self) -> Optional[Tuple[float, float]]:
        """
        Return (row, col) centroid of the equipment in the grid.
        Returns None if the equipment has not been placed yet.
        """
        if self.position is None:
            return None
        r, c = self.position
        return (r + self.effective_height / 2.0,
                c + self.effective_width  / 2.0)

    def cells(self) -> list:
        """
        Return every (row, col) cell covered by this equipment.
        Returns an empty list if the equipment is unplaced.
        """
        if self.position is None:
            return []
        r, c = self.position
        return [
            (r + dr, c + dc)
            for dr in range(self.effective_height)
            for dc in range(self.effective_width)
        ]

    def rotate(self) -> None:
        """Toggle the rotation flag (swaps effective width ↔ height)."""
        self.rotated = not self.rotated

    def clone(self) -> "Equipment":
        """Return a shallow copy with the same placement state."""
        return Equipment(
            name     = self.name,
            width    = self.width,
            height   = self.height,
            fixed    = self.fixed,
            color    = self.color,
            position = self.position,
            rotated  = self.rotated,
        )

    def __repr__(self) -> str:
        rot = " [rotated]" if self.rotated else ""
        pos = f" @ {self.position}" if self.position else " [unplaced]"
        return f"Equipment({self.name} {self.effective_width}×{self.effective_height}{rot}{pos})"


# ------------------------------------------------------------------ #
# Flow matrix                                                          #
# ------------------------------------------------------------------ #

def build_sample_flow_matrix(n: int) -> np.ndarray:
    """
    Build a symmetric flow matrix for *n* equipment items.
    Values represent trips-per-day between pairs of machines.
    """
    # Named indices for clarity (matches SAMPLE_EQUIPMENT order)
    # 0=Receiving, 1=CNC, 2=Assembly, 3=Painting, 4=QC, 5=Shipping
    F = np.array([
        # Rcv  CNC  Asm  Pnt  QC   Shp
        [  0,   20,   5,   0,   0,  10],   # 0 Receiving
        [ 20,    0,  30,  10,   5,   0],   # 1 CNC Machine
        [  5,   30,   0,  25,  15,   0],   # 2 Assembly
        [  0,   10,  25,   0,  20,   0],   # 3 Painting
        [  0,    5,  15,  20,   0,  40],   # 4 Quality Control
        [ 10,    0,   0,   0,  40,   0],   # 5 Shipping
    ], dtype=float)

    # Ensure the matrix is square and matches n
    assert F.shape == (n, n), (
        f"Flow matrix shape {F.shape} does not match equipment count {n}."
    )
    return F


# ------------------------------------------------------------------ #
# Sample equipment list                                               #
# ------------------------------------------------------------------ #

SAMPLE_EQUIPMENT = [
    Equipment(name="Receiving",        width=4, height=3, color="#4CAF50"),  # 0
    Equipment(name="CNC Machine",      width=3, height=3, color="#2196F3"),  # 1
    Equipment(name="Assembly",         width=5, height=4, color="#FF9800"),  # 2
    Equipment(name="Painting",         width=3, height=4, color="#9C27B0"),  # 3
    Equipment(name="Quality Control",  width=4, height=3, color="#F44336"),  # 4
    Equipment(name="Shipping",         width=4, height=3, color="#00BCD4"),  # 5
]

FLOW_MATRIX = build_sample_flow_matrix(len(SAMPLE_EQUIPMENT))
