# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Particle segmentation pipeline using Cellpose 4.x for instance segmentation of microscopy images. Segments densely packed polygonal cells/particles and outputs labeled masks, statistics, and visualizations.

## Commands

```bash
# Activate environment (required before any Python commands)
source venv/bin/activate

# Run segmentation on an image
python segment.py <image_path> -o <output_dir>

# With manual diameter specification
python segment.py image.png -d 30

# CPU-only mode
python segment.py image.png --cpu

# Generate analysis dashboard (after segmentation)
python dashboard.py image.png -m output/masks.npy -o output/report.html
```

## Architecture

Single-file pipeline (`segment.py`) with this flow:

```
load_image → preprocess → segment_cells → compute_cell_stats → visualize_results → save_results
```

Key functions:
- `run_pipeline()` - Main entry point, orchestrates full pipeline
- `segment_cells()` - Wraps Cellpose 4.x `CellposeModel.eval()`
- `compute_cell_stats()` - Extracts area, centroid, bbox per cell from mask array

## Cellpose 4.x API Notes

Cellpose 4.x changed its API from earlier versions:
- Use `models.CellposeModel(gpu=True)` (not `models.Cellpose`)
- `model.eval()` returns 3 values: `(masks, flows, styles)` - not 4
- `model_type` parameter is deprecated and ignored
- `channels` parameter is deprecated

## Tuning Parameters

In `segment_cells()`, adjust these `model.eval()` parameters:
- `flow_threshold` (0.0-1.0, default 0.4): Lower = more cells, higher = fewer
- `cellprob_threshold` (-6.0 to 6.0, default 0.0): Lower = larger cells
- `diameter`: Cell size in pixels, None for auto-detection

## Output Format

- `masks.npy`: H×W array, 0=background, 1,2,3...=cell IDs
- `stats.json`: `{cell_count, image_shape, cells: [{id, area, centroid, bbox}]}`
- `segmentation.png`: 4-panel visualization
- `report.html`: Self-contained HTML dashboard with full analysis
- `report.csv`: All metrics for all cells

## Dashboard (dashboard.py)

Generates publication-ready HTML reports with:
- Size metrics: area, perimeter, equivalent diameter, convex hull
- Shape metrics: circularity, aspect ratio, solidity, eccentricity, roundness
- Spatial metrics: density, coverage, nearest neighbor distances, dispersion index

Key functions:
- `compute_all_metrics(masks)` → DataFrame with all cell metrics using `skimage.measure.regionprops`
- `compute_spatial_metrics(df, masks)` → Spatial distribution analysis using `scipy.spatial.KDTree`
- `generate_report(image_path, masks_path, output_path)` → Main entry point
