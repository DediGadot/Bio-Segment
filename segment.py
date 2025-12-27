#!/usr/bin/env python3
"""
SOTA Particle Segmentation Pipeline using Cellpose
Segments individual cells/particles from microscopy images.
"""

import json
import numpy as np
import cv2
from pathlib import Path
from cellpose import models, utils
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def load_image(image_path: str) -> np.ndarray:
    """Load image and convert to grayscale if needed."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def preprocess(img: np.ndarray) -> np.ndarray:
    """Preprocess image for segmentation."""
    # Convert to grayscale for Cellpose
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    return gray


def segment_cells(img: np.ndarray, diameter: float = None, gpu: bool = True) -> tuple:
    """
    Run Cellpose segmentation.

    Args:
        img: Grayscale or RGB image
        diameter: Expected cell diameter in pixels (None = auto-detect)
        gpu: Use GPU acceleration

    Returns:
        masks: Label array where each cell has unique integer
        flows: Flow fields used for segmentation
        styles: Style vectors
        diams: Estimated diameter
    """
    # Cellpose 4.x uses CellposeModel
    model = models.CellposeModel(gpu=gpu)

    # Run segmentation - Cellpose 4.x returns (masks, flows, styles)
    masks, flows, styles = model.eval(
        img,
        diameter=diameter,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
    )

    # Estimate diameter from masks if not provided
    if diameter is None and masks.max() > 0:
        # Estimate from mean cell area
        areas = [np.sum(masks == i) for i in range(1, masks.max() + 1)]
        mean_area = np.mean(areas) if areas else 0
        diams = 2 * np.sqrt(mean_area / np.pi) if mean_area > 0 else 30.0
    else:
        diams = diameter if diameter else 30.0

    return masks, flows, styles, diams


def compute_cell_stats(masks: np.ndarray) -> list:
    """Compute statistics for each segmented cell."""
    stats = []
    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels != 0]  # Remove background

    for label in unique_labels:
        cell_mask = masks == label
        area = np.sum(cell_mask)

        # Compute centroid
        coords = np.where(cell_mask)
        centroid_y = np.mean(coords[0])
        centroid_x = np.mean(coords[1])

        # Compute bounding box
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()

        stats.append({
            "id": int(label),
            "area": int(area),
            "centroid": [float(centroid_x), float(centroid_y)],
            "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)]
        })

    return stats


def get_outlines(masks: np.ndarray) -> list:
    """Extract cell outlines from mask."""
    outlines = utils.outlines_list(masks)
    return outlines


def create_colormap(n_colors: int) -> ListedColormap:
    """Create a random colormap for visualization."""
    np.random.seed(42)
    colors = np.random.rand(n_colors, 3)
    colors[0] = [0, 0, 0]  # Background is black
    return ListedColormap(colors)


def visualize_results(img: np.ndarray, masks: np.ndarray,
                      outlines: list, output_dir: Path) -> None:
    """Generate and save visualizations."""
    n_cells = masks.max()
    cmap = create_colormap(n_cells + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    # Original image
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    # Mask overlay
    axes[0, 1].imshow(img)
    mask_overlay = np.ma.masked_where(masks == 0, masks)
    axes[0, 1].imshow(mask_overlay, cmap=cmap, alpha=0.5)
    axes[0, 1].set_title(f"Segmentation Overlay ({n_cells} cells)")
    axes[0, 1].axis("off")

    # Instance segmentation (colored masks)
    axes[1, 0].imshow(masks, cmap=cmap)
    axes[1, 0].set_title("Instance Segmentation")
    axes[1, 0].axis("off")

    # Outlines only
    axes[1, 1].imshow(img)
    outline_img = np.zeros((*masks.shape, 4), dtype=np.float32)
    for outline in outlines:
        outline_img[outline[:, 1], outline[:, 0]] = [1, 0, 0, 1]  # Red outlines
    axes[1, 1].imshow(outline_img)
    axes[1, 1].set_title("Cell Outlines")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "segmentation.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved visualization to {output_dir / 'segmentation.png'}")


def save_results(masks: np.ndarray, stats: list, output_dir: Path) -> None:
    """Save segmentation results."""
    # Save masks as numpy array
    np.save(output_dir / "masks.npy", masks)
    print(f"Saved masks to {output_dir / 'masks.npy'}")

    # Save statistics as JSON
    results = {
        "cell_count": int(masks.max()),
        "image_shape": list(masks.shape),
        "cells": stats
    }
    with open(output_dir / "stats.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved statistics to {output_dir / 'stats.json'}")


def run_pipeline(image_path: str, output_dir: str = "output",
                 diameter: float = None, gpu: bool = True) -> dict:
    """
    Run the full segmentation pipeline.

    Args:
        image_path: Path to input image
        output_dir: Directory for output files
        diameter: Expected cell diameter (None = auto)
        gpu: Use GPU

    Returns:
        Dictionary with masks, stats, and cell count
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    print(f"Loading image: {image_path}")
    img = load_image(image_path)
    print(f"Image shape: {img.shape}")

    print("Preprocessing...")
    gray = preprocess(img)

    print("Running Cellpose segmentation...")
    masks, flows, styles, diams = segment_cells(
        gray, diameter=diameter, gpu=gpu
    )
    print(f"Detected diameter: {diams:.1f} pixels")
    print(f"Found {masks.max()} cells")

    print("Computing cell statistics...")
    stats = compute_cell_stats(masks)

    print("Extracting outlines...")
    outlines = get_outlines(masks)

    print("Generating visualizations...")
    visualize_results(img, masks, outlines, output_path)

    print("Saving results...")
    save_results(masks, stats, output_path)

    return {
        "masks": masks,
        "stats": stats,
        "cell_count": int(masks.max()),
        "diameter": float(diams)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segment particles/cells in images")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("-d", "--diameter", type=float, default=None,
                        help="Expected cell diameter in pixels (auto if not set)")
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of GPU")

    args = parser.parse_args()

    results = run_pipeline(
        image_path=args.image,
        output_dir=args.output,
        diameter=args.diameter,
        gpu=not args.cpu
    )

    print(f"\nSegmentation complete!")
    print(f"Total cells found: {results['cell_count']}")
    print(f"Estimated cell diameter: {results['diameter']:.1f} pixels")
