# Particle Segmentation Pipeline

A state-of-the-art instance segmentation pipeline for microscopy images using [Cellpose](https://github.com/MouseLand/cellpose). Designed for segmenting densely packed polygonal cells and particles from microscopy data.

![Segmentation Results](output/segmentation.png)

## Features

- **SOTA Deep Learning**: Uses Cellpose 4.x with GPU acceleration
- **Instance Segmentation**: Each cell/particle gets a unique label
- **Auto-diameter Detection**: Automatically estimates cell size
- **Comprehensive Output**: Masks, outlines, statistics, and visualizations
- **Publication-Ready Dashboard**: HTML reports with full geometric and spatial analysis
- **Easy to Use**: Single command to segment any image

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended)
- ~2GB VRAM for inference

## Installation

```bash
# Clone or navigate to the repository
cd nir

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### CPU-Only Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Quick Start

```bash
# Activate environment
source venv/bin/activate

# Run segmentation
python segment.py your_image.png
```

## Usage

### Basic Usage

```bash
python segment.py <image_path> [options]
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `-o, --output` | Output directory | `output` |
| `-d, --diameter` | Expected cell diameter in pixels | Auto-detect |
| `--cpu` | Use CPU instead of GPU | GPU enabled |

### Examples

```bash
# Segment with auto-detected diameter
python segment.py microscopy_image.tif

# Specify output directory
python segment.py image.png -o results/experiment1

# Manual diameter (useful if auto-detection fails)
python segment.py image.png -d 30

# Use CPU (slower but works without GPU)
python segment.py image.png --cpu
```

## Output

The pipeline generates the following files in the output directory:

```
output/
├── segmentation.png   # 4-panel visualization
├── masks.npy          # NumPy array with instance labels
└── stats.json         # Per-cell statistics
```

### Output Files

#### `segmentation.png`
Four-panel visualization showing:
- Original image
- Segmentation overlay with colored masks
- Instance segmentation map
- Cell outlines

#### `masks.npy`
NumPy array where each pixel contains:
- `0` = background
- `1, 2, 3, ...` = unique cell/particle IDs

```python
import numpy as np
masks = np.load('output/masks.npy')
print(f"Number of cells: {masks.max()}")
```

#### `stats.json`
JSON file with cell statistics:

```json
{
  "cell_count": 877,
  "image_shape": [225, 225],
  "cells": [
    {
      "id": 1,
      "area": 33,
      "centroid": [12.4, 2.5],
      "bbox": [9, 0, 15, 5]
    }
  ]
}
```

## Python API

```python
from segment import run_pipeline, load_image, segment_cells

# Run full pipeline
results = run_pipeline(
    image_path="image.png",
    output_dir="output",
    diameter=None,  # Auto-detect
    gpu=True
)

print(f"Found {results['cell_count']} cells")
print(f"Estimated diameter: {results['diameter']:.1f} px")

# Access masks directly
masks = results['masks']
stats = results['stats']
```

### Low-Level API

```python
import numpy as np
from segment import load_image, preprocess, segment_cells, compute_cell_stats

# Load and preprocess
img = load_image("image.png")
gray = preprocess(img)

# Segment
masks, flows, styles, diams = segment_cells(gray, diameter=None, gpu=True)

# Compute statistics
stats = compute_cell_stats(masks)
```

## Analysis Dashboard

Generate publication-ready HTML reports with comprehensive geometric and spatial analysis:

```bash
# Generate report after segmentation
python dashboard.py image.png -m output/masks.npy -o output/report.html
```

### Dashboard Contents

The HTML report includes:

1. **Summary Panel** - Cell count, coverage, key metrics with 95% confidence intervals
2. **Size Distributions** - Histograms and boxplots for area, diameter, perimeter
3. **Shape Analysis** - Circularity, aspect ratio, solidity, eccentricity scatter plots
4. **Spatial Analysis** - Density heatmap, nearest neighbor distances, dispersion index
5. **Correlation Matrix** - Metric correlations heatmap
6. **Data Tables** - Full statistics, exportable to CSV

### Metrics Computed

| Category | Metrics |
|----------|---------|
| **Size** | Area, perimeter, equivalent diameter, convex hull area |
| **Shape** | Circularity, aspect ratio, solidity, eccentricity, roundness |
| **Spatial** | Cell density, coverage %, nearest neighbor distances, dispersion index (R) |

### Output Files

```
output/
├── report.html    # Self-contained HTML report (open in browser)
└── report.csv     # Full metrics for all cells (for further analysis)
```

## Configuration

### Tuning Segmentation Parameters

Edit `segment.py` to adjust Cellpose parameters:

```python
masks, flows, styles = model.eval(
    img,
    diameter=diameter,
    flow_threshold=0.4,      # Lower = more cells, higher = fewer cells
    cellprob_threshold=0.0,  # Lower = larger cells, higher = smaller cells
)
```

| Parameter | Effect | Range |
|-----------|--------|-------|
| `flow_threshold` | Controls cell separation | 0.0 - 1.0 (default: 0.4) |
| `cellprob_threshold` | Controls cell detection sensitivity | -6.0 - 6.0 (default: 0.0) |
| `diameter` | Expected cell size in pixels | Any positive float |

### Tips for Better Results

1. **Over-segmentation**: Increase `flow_threshold` (e.g., 0.6)
2. **Under-segmentation**: Decrease `flow_threshold` (e.g., 0.2)
3. **Missing small cells**: Decrease `cellprob_threshold` (e.g., -2.0)
4. **Too many false positives**: Increase `cellprob_threshold` (e.g., 2.0)
5. **Wrong cell sizes**: Manually specify `diameter`

## Supported Image Formats

- PNG, JPEG, TIFF, BMP
- Grayscale or RGB
- 8-bit or 16-bit
- Multi-panel images (automatically processed as single image)

## Project Structure

```
nir/
├── segment.py              # Main segmentation pipeline
├── dashboard.py            # Analysis report generator
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── CLAUDE.md               # AI assistant guidance
├── nir.jpeg                # Example input image
├── output/                 # Results
│   ├── segmentation.png    # Segmentation visualization
│   ├── masks.npy           # Instance masks
│   ├── stats.json          # Basic statistics
│   ├── report.html         # Full analysis dashboard
│   └── report.csv          # Metrics CSV
├── venv/                   # Python virtual environment
└── docs/
    └── plans/              # Design documentation
```

## Technical Details

### Algorithm

The pipeline uses [Cellpose](https://www.nature.com/articles/s41592-020-01018-x), a deep learning model that:

1. Predicts horizontal and vertical gradients pointing to cell centers
2. Uses gradient flow to group pixels belonging to the same cell
3. Handles touching/adjacent cells through flow field dynamics

### Why Cellpose?

- **Purpose-built** for cell segmentation (unlike general models like SAM)
- **Handles touching cells** via gradient flow representation
- **Pre-trained** on diverse cell images - works out-of-the-box
- **GPU accelerated** for fast inference

### Model

Uses the default Cellpose model trained on:
- Cytoplasm images from various microscopy modalities
- Fluorescence and brightfield images
- Diverse cell types and morphologies

## Troubleshooting

### CUDA Out of Memory

```bash
# Use CPU instead
python segment.py image.png --cpu

# Or reduce image size before processing
```

### No Cells Detected

```bash
# Try specifying diameter manually
python segment.py image.png -d 50

# Or adjust cellprob_threshold in segment.py
```

### Too Many/Few Cells

Adjust `flow_threshold` in `segment.py`:
- More cells: lower value (0.2)
- Fewer cells: higher value (0.6)

## Citation

If you use this pipeline in your research, please cite Cellpose:

```bibtex
@article{stringer2021cellpose,
  title={Cellpose: a generalist algorithm for cellular segmentation},
  author={Stringer, Carsen and Wang, Tim and Michaelos, Michalis and Pachitariu, Marius},
  journal={Nature Methods},
  volume={18},
  pages={100--106},
  year={2021}
}
```

## License

This project is provided as-is for research and educational purposes.

Cellpose is licensed under BSD 3-Clause License.
