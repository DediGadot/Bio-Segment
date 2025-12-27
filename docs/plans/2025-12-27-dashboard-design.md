# Dashboard Design: Segmentation Analysis Report

**Date:** 2025-12-27
**Type:** Static HTML report, publication-ready, single-image analysis

## Overview

Generate a comprehensive HTML report with geometric analysis of segmented cells. Self-contained file with embedded images and inline CSS for portability.

## Report Structure

1. **Header** - Title, timestamp, filename
2. **Summary Panel** - Images + key metrics table
3. **Size Distributions** - Histograms, boxplots for area/diameter/perimeter
4. **Shape Analysis** - Circularity, aspect ratio, solidity, eccentricity
5. **Spatial Analysis** - Density heatmap, nearest neighbor distances
6. **Data Tables** - Full statistics, exportable

## Metrics Computed

### Size Metrics
- Area (px²)
- Perimeter (px)
- Equivalent diameter
- Convex hull area
- Bounding box dimensions

### Shape Metrics
- Circularity: 4π × area / perimeter²
- Aspect ratio: major_axis / minor_axis
- Solidity: area / convex_hull_area
- Eccentricity (0=circle, 1=line)
- Roundness: 4 × area / (π × major_axis²)

### Spatial Metrics
- Cell density (cells/px²)
- Coverage (% area)
- Nearest neighbor distances
- Spatial dispersion index

### Statistics per Metric
- Mean ± SD
- Median (IQR)
- 95% CI
- Min/Max
- CV%

## Visualizations

1. Image panel (original, overlay, outlines)
2. Size distribution histograms with KDE
3. Shape scatter plots (circularity vs area)
4. Spatial density heatmap
5. Nearest neighbor distance histogram
6. Metric correlation matrix

## Implementation

File: `dashboard.py`

Functions:
- `compute_all_metrics(masks)` → DataFrame
- `compute_summary_stats(df)` → dict
- `generate_figures(img, masks, df)` → dict of figures
- `render_html(...)` → HTML string
- `generate_report(image_path, output_path)` → saves file

## Dependencies

- scipy (spatial statistics, regionprops)
- pandas (DataFrames, tables)
- scikit-image (region properties)
- Base64 encoding for embedded images
