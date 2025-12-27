# Particle Segmentation Pipeline Design

**Date:** 2025-12-27
**Goal:** Instance segmentation of polygonal cells in microscopy images

## Problem

Segment individual honeycomb-shaped cells (likely endothelial cells) from microscopy images. The image contains densely packed, touching polygonal cells that need to be individually identified.

## Solution

Use Cellpose with the `cyto2` pre-trained model. Cellpose is specifically designed for cell instance segmentation and handles touching cells via gradient flow representation.

## Architecture

```
Input Image → Preprocessing → Cellpose (cyto2) → Postprocessing → Outputs
```

### Components

1. **Preprocessing**: Normalize intensity, handle multi-panel images
2. **Cellpose Model**: `cyto2` model with GPU acceleration
3. **Postprocessing**: Filter artifacts, compute statistics
4. **Visualization**: Overlay masks, outlines, instance coloring

## Configuration

- Model: `cyto2`
- Channels: `[0, 0]` (grayscale)
- Diameter: auto-detected
- Flow threshold: 0.4
- GPU: Enabled (RTX 4060)

## Output Format

- `masks.npy`: H×W array with cell labels (1, 2, 3...)
- `segmentation.png`: Visual overlay
- `stats.json`: Cell count, areas, centroids

## Dependencies

- cellpose
- torch (CUDA)
- numpy
- opencv-python
- matplotlib

## File Structure

```
nir/
├── segment.py          # Main pipeline
├── requirements.txt    # Dependencies
├── output/             # Results
└── docs/plans/         # This design
```
