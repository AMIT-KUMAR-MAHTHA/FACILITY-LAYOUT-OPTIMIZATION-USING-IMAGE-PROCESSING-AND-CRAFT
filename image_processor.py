"""
image_processor.py
------------------
Reads a facility layout image, converts it to a binary occupancy map,
and optionally generates a synthetic placeholder image when no real
image is available.

Binary convention
-----------------
  0  → blocked  (dark pixels / walls / obstacles)
  1  → free     (light pixels / open floor)
"""

import cv2
import numpy as np
from pathlib import Path


class ImageProcessor:
    """
    Converts a facility image into a binary grid-ready occupancy map.

    Parameters
    ----------
    threshold   : Pixel intensity cut-off (0-255). Pixels above this
                  value are treated as free space.
    blur_kernel : Odd integer for Gaussian pre-smoothing (0 = disabled).
    """

    def __init__(self, threshold: int = 127, blur_kernel: int = 3):
        self.threshold   = threshold
        self.blur_kernel = blur_kernel
        self._raw_gray:   np.ndarray | None = None   # grayscale image
        self._binary_map: np.ndarray | None = None   # H×W uint8 (0 or 1)

    # ---------------------------------------------------------------- #
    # Public interface                                                  #
    # ---------------------------------------------------------------- #

    def load(self, image_path: str) -> np.ndarray:
        """
        Load an image from disk and compute the binary occupancy map.

        Returns
        -------
        binary_map : np.ndarray of shape (H, W), dtype uint8
                     Values are 0 (blocked) or 1 (free).
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")

        print(f"[ImageProcessor] Loaded '{path.name}' "
              f"({img.shape[1]}×{img.shape[0]} px)")

        self._raw_gray   = self._to_gray(img)
        self._binary_map = self._binarise(self._raw_gray)
        return self._binary_map.copy()

    def resize(self, target_width: int, target_height: int) -> np.ndarray:
        """
        Resize the binary map to the requested pixel dimensions.
        Must be called *after* load().
        """
        if self._binary_map is None:
            raise RuntimeError("Call load() before resize().")

        resized = cv2.resize(
            self._binary_map.astype(np.uint8) * 255,
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        )
        self._binary_map = (resized > 127).astype(np.uint8)
        print(f"[ImageProcessor] Resized binary map → "
              f"{target_width}×{target_height} px")
        return self._binary_map.copy()

    @property
    def binary_map(self) -> np.ndarray | None:
        """Return the current binary occupancy map (or None if unloaded)."""
        return self._binary_map.copy() if self._binary_map is not None else None

    @property
    def shape(self):
        """Return (height, width) of the binary map."""
        if self._binary_map is None:
            raise RuntimeError("No image loaded yet.")
        return self._binary_map.shape

    # ---------------------------------------------------------------- #
    # Static helpers                                                    #
    # ---------------------------------------------------------------- #

    def _to_gray(self, img: np.ndarray) -> np.ndarray:
        """Convert BGR/BGRA → grayscale; apply optional Gaussian blur."""
        if img.ndim == 2:
            gray = img
        elif img.shape[2] == 4:
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if self.blur_kernel > 1:
            k = self.blur_kernel | 1          # ensure odd
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        return gray

    def _binarise(self, gray: np.ndarray) -> np.ndarray:
        """
        Apply binary threshold.
        Pixels > threshold → 1 (free)
        Pixels ≤ threshold → 0 (blocked)
        """
        _, binary = cv2.threshold(
            gray, self.threshold, 1, cv2.THRESH_BINARY
        )
        free_pct = binary.mean() * 100
        print(f"[ImageProcessor] Binary map: "
              f"{binary.shape[1]}×{binary.shape[0]} px | "
              f"{free_pct:.1f}% free space")
        return binary.astype(np.uint8)

    # ---------------------------------------------------------------- #
    # Synthetic image generator                                         #
    # ---------------------------------------------------------------- #

    @staticmethod
    def generate_synthetic(
        width:        int = 600,
        height:       int = 400,
        save_path:    str = "synthetic_layout.png",
        wall_color:   int = 0,    # black
        floor_color:  int = 255,  # white
        wall_width:   int = 8,
    ) -> str:
        """
        Create a simple synthetic facility floor-plan image and save it.

        The generated image contains:
          • An outer boundary wall
          • A few internal walls/pillars acting as obstacles

        Returns the path of the saved image.
        """
        canvas = np.full((height, width), floor_color, dtype=np.uint8)

        # Outer boundary walls
        cv2.rectangle(canvas, (0, 0), (width - 1, height - 1),
                      wall_color, wall_width)

        # Horizontal internal divider (partial)
        cv2.line(canvas,
                 (int(width * 0.25), int(height * 0.45)),
                 (int(width * 0.60), int(height * 0.45)),
                 wall_color, wall_width)

        # Vertical internal divider (partial)
        cv2.line(canvas,
                 (int(width * 0.55), int(height * 0.10)),
                 (int(width * 0.55), int(height * 0.45)),
                 wall_color, wall_width)

        # Small pillars / obstacles
        for (cx, cy, r) in [
            (int(width * 0.15), int(height * 0.70), 12),
            (int(width * 0.80), int(height * 0.25), 12),
            (int(width * 0.80), int(height * 0.70), 12),
        ]:
            cv2.circle(canvas, (cx, cy), r, wall_color, -1)

        cv2.imwrite(save_path, canvas)
        print(f"[ImageProcessor] Synthetic layout saved → '{save_path}'")
        return save_path
