"""
main.py
-------
Entry point for the Grid-Based Facility Layout Optimisation System.

Pipeline
--------
  1. Generate (or load) a facility image
  2. Convert image → binary pixel map (ImageProcessor)
  3. Convert pixel map → grid (GridGenerator)
  4. Load equipment + flow matrix
  5. Place equipment randomly in the grid (LayoutEngine)
  6. Run CRAFT optimisation (CRAFTOptimizer)
  7. Visualise and save results

Usage
-----
  python main.py                          # uses synthetic image
  python main.py --image my_floor.png    # uses real image
  python main.py --cell-size 15 --seed 7 # custom grid resolution
"""

import argparse
import copy
import os
import sys

import matplotlib
matplotlib.use("Agg")   # non-interactive backend – renders to files
import matplotlib.pyplot as plt

# ── Project modules ──────────────────────────────────────────────────
from image_processor  import ImageProcessor
from grid_generator   import GridGenerator
from equipment        import SAMPLE_EQUIPMENT, FLOW_MATRIX
from layout_engine    import LayoutEngine
from craft_algorithm  import CRAFTOptimizer
from visualization    import (compare_layouts, plot_cost_history,
                               plot_flow_heatmap, draw_layout)


# ------------------------------------------------------------------ #
# CLI arguments                                                       #
# ------------------------------------------------------------------ #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Grid-Based Facility Layout Optimisation (CRAFT)"
    )
    p.add_argument(
        "--image", type=str, default=None,
        help="Path to facility layout image (PNG/JPG). "
             "If omitted, a synthetic image is generated."
    )
    p.add_argument(
        "--cell-size", type=int, default=20,
        help="Grid cell size in pixels (default: 20)."
    )
    p.add_argument(
        "--threshold", type=int, default=127,
        help="Pixel brightness threshold for free/blocked (default: 127)."
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)."
    )
    p.add_argument(
        "--max-iter", type=int, default=100,
        help="Maximum CRAFT iterations (default: 100)."
    )
    p.add_argument(
        "--no-rotation", action="store_true",
        help="Disable equipment rotation during optimisation."
    )
    p.add_argument(
        "--output-dir", type=str, default="output",
        help="Directory to save output figures (default: ./output)."
    )
    return p.parse_args()


# ------------------------------------------------------------------ #
# Main pipeline                                                       #
# ------------------------------------------------------------------ #

def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "═" * 60)
    print("  Grid-Based Facility Layout Optimisation")
    print("  CRAFT Algorithm  |  Python + OpenCV + Matplotlib")
    print("═" * 60 + "\n")

    # ── Step 1: Image ─────────────────────────────────────────────────
    processor = ImageProcessor(threshold=args.threshold, blur_kernel=3)

    if args.image:
        if not os.path.exists(args.image):
            print(f"[ERROR] Image not found: {args.image}")
            sys.exit(1)
        image_path = args.image
    else:
        print("[main] No image provided – generating synthetic floor plan …")
        image_path = os.path.join(args.output_dir, "synthetic_layout.png")
        ImageProcessor.generate_synthetic(
            width=600, height=400, save_path=image_path
        )

    binary_map = processor.load(image_path)

    # ── Step 2: Grid ──────────────────────────────────────────────────
    grid_gen = GridGenerator(
        cell_size=args.cell_size, free_threshold=0.65
    )
    grid = grid_gen.generate(binary_map)

    print("\n[main] ASCII preview of generated grid:")
    grid_gen.print_ascii(max_cols=70)
    print()

    # ── Step 3: Equipment & flow ──────────────────────────────────────
    equipment  = SAMPLE_EQUIPMENT   # list of Equipment objects
    flow       = FLOW_MATRIX        # n×n numpy array

    print(f"[main] Equipment ({len(equipment)} items):")
    for eq in equipment:
        print(f"  • {eq.name:<22}  {eq.width}×{eq.height} cells")

    # Plot flow heatmap
    fig_flow = plot_flow_heatmap(flow, equipment)
    flow_path = os.path.join(args.output_dir, "flow_matrix.png")
    fig_flow.savefig(flow_path, dpi=120, bbox_inches="tight")
    plt.close(fig_flow)
    print(f"[main] Flow matrix saved → {flow_path}")

    # ── Step 4: Initial placement ─────────────────────────────────────
    engine = LayoutEngine(
        grid_gen=grid_gen,
        equipment=equipment,
        flow=flow,
        seed=args.seed,
    )

    print("\n[main] Placing equipment randomly …")
    success = engine.place_randomly(max_attempts=50_000)
    if not success:
        print("[ERROR] Could not place all equipment.  "
              "Try a larger image, smaller cell size, or fewer/smaller equipment.")
        sys.exit(1)

    engine.print_layout()

    initial_cost     = engine.total_cost()
    initial_snapshot = engine.snapshot()   # deep copy for later comparison

    # Save initial layout figure
    fig_init = plt.figure(figsize=(10, 7))
    ax_init  = fig_init.add_subplot(111)
    draw_layout(grid, equipment,
                title="Initial Layout", cost=initial_cost, ax=ax_init)
    init_path = os.path.join(args.output_dir, "layout_initial.png")
    fig_init.savefig(init_path, dpi=120, bbox_inches="tight")
    plt.close(fig_init)
    print(f"[main] Initial layout saved → {init_path}")

    # ── Step 5: CRAFT optimisation ────────────────────────────────────
    optimizer = CRAFTOptimizer(
        engine         = engine,
        max_iterations = args.max_iter,
        allow_rotation = not args.no_rotation,
        verbose        = True,
    )

    print()
    final_cost = optimizer.optimise()
    engine.print_layout()

    results = optimizer.summary()
    print(f"\n{'─'*40}")
    print(f"  Initial cost   : {results['initial_cost']:.4f}")
    print(f"  Final cost     : {results['final_cost']:.4f}")
    print(f"  Improvement    : {results['improvement_pct']:.2f}%")
    print(f"  Swaps accepted : {results['n_swaps']}")
    print(f"{'─'*40}\n")

    optimised_snapshot = engine.snapshot()

    # ── Step 6: Visualisations ────────────────────────────────────────

    # Comparison figure
    fig_cmp = compare_layouts(
        grid          = grid,
        initial_eq    = initial_snapshot,
        optimised_eq  = optimised_snapshot,
        initial_cost  = initial_cost,
        final_cost    = final_cost,
    )
    cmp_path = os.path.join(args.output_dir, "layout_comparison.png")
    fig_cmp.savefig(cmp_path, dpi=120, bbox_inches="tight")
    plt.close(fig_cmp)
    print(f"[main] Comparison figure saved → {cmp_path}")

    # Convergence curve
    fig_conv = plot_cost_history(
        results["cost_history"],
        results["swap_history"],
    )
    conv_path = os.path.join(args.output_dir, "cost_convergence.png")
    fig_conv.savefig(conv_path, dpi=120, bbox_inches="tight")
    plt.close(fig_conv)
    print(f"[main] Convergence plot saved → {conv_path}")

    # Optimised layout standalone
    fig_opt = plt.figure(figsize=(10, 7))
    ax_opt  = fig_opt.add_subplot(111)
    draw_layout(grid, equipment,
                title="Optimised Layout", cost=final_cost, ax=ax_opt)
    opt_path = os.path.join(args.output_dir, "layout_optimised.png")
    fig_opt.savefig(opt_path, dpi=120, bbox_inches="tight")
    plt.close(fig_opt)
    print(f"[main] Optimised layout saved → {opt_path}")

    print("\n✓  All outputs written to:", os.path.abspath(args.output_dir))
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
