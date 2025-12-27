#!/usr/bin/env python3
"""
Publication-Ready Segmentation Analysis Dashboard
Generates comprehensive HTML reports with geometric and spatial statistics.
"""

import base64
import io
import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage, stats
from scipy.spatial import distance, KDTree
from skimage import measure

# Set publication-quality defaults
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'sans-serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


def compute_all_metrics(masks: np.ndarray) -> pd.DataFrame:
    """
    Compute comprehensive metrics for each segmented cell.

    Returns DataFrame with columns for all size, shape, and position metrics.
    """
    props = measure.regionprops(masks)

    records = []
    for prop in props:
        # Size metrics
        area = prop.area
        perimeter = prop.perimeter
        # Use newer API names (scikit-image 0.26+)
        equiv_diameter = getattr(prop, 'equivalent_diameter_area', None) or prop.equivalent_diameter
        convex_area = getattr(prop, 'area_convex', None) or prop.convex_area
        bbox = prop.bbox  # (min_row, min_col, max_row, max_col)
        bbox_width = bbox[3] - bbox[1]
        bbox_height = bbox[2] - bbox[0]

        # Use newer API names for axis lengths
        major_axis = getattr(prop, 'axis_major_length', None) or prop.major_axis_length
        minor_axis = getattr(prop, 'axis_minor_length', None) or prop.minor_axis_length

        # Shape metrics
        circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0
        solidity = area / convex_area if convex_area > 0 else 0
        aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 1
        eccentricity = prop.eccentricity
        roundness = (4 * area / (np.pi * major_axis ** 2)) if major_axis > 0 else 0

        # Position
        centroid_y, centroid_x = prop.centroid

        records.append({
            'id': prop.label,
            'area': area,
            'perimeter': perimeter,
            'equiv_diameter': equiv_diameter,
            'convex_area': convex_area,
            'bbox_width': bbox_width,
            'bbox_height': bbox_height,
            'circularity': circularity,
            'solidity': solidity,
            'aspect_ratio': aspect_ratio,
            'eccentricity': eccentricity,
            'roundness': roundness,
            'centroid_x': centroid_x,
            'centroid_y': centroid_y,
            'major_axis': major_axis,
            'minor_axis': minor_axis,
        })

    return pd.DataFrame(records)


def compute_spatial_metrics(df: pd.DataFrame, masks: np.ndarray) -> dict:
    """Compute spatial distribution metrics."""
    if len(df) < 2:
        return {
            'density': 0,
            'coverage': 0,
            'nn_distances': [],
            'nn_mean': 0,
            'nn_std': 0,
            'dispersion_index': 1.0,
        }

    # Cell density
    image_area = masks.shape[0] * masks.shape[1]
    cell_area = (masks > 0).sum()
    density = len(df) / image_area
    coverage = cell_area / image_area * 100

    # Nearest neighbor distances
    centroids = df[['centroid_x', 'centroid_y']].values
    tree = KDTree(centroids)
    nn_distances, _ = tree.query(centroids, k=2)  # k=2 because first is self
    nn_distances = nn_distances[:, 1]  # Take second nearest (first is self with dist=0)

    nn_mean = np.mean(nn_distances)
    nn_std = np.std(nn_distances)

    # Clark-Evans dispersion index (R)
    # R < 1: clustered, R = 1: random, R > 1: uniform
    expected_nn = 0.5 / np.sqrt(density) if density > 0 else 0
    dispersion_index = nn_mean / expected_nn if expected_nn > 0 else 1.0

    return {
        'density': density,
        'coverage': coverage,
        'nn_distances': nn_distances,
        'nn_mean': nn_mean,
        'nn_std': nn_std,
        'dispersion_index': dispersion_index,
        'expected_nn': expected_nn,
    }


def compute_summary_stats(df: pd.DataFrame, spatial: dict) -> dict:
    """Compute summary statistics with confidence intervals."""

    def get_stats(series):
        n = len(series)
        mean = series.mean()
        std = series.std()
        median = series.median()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        se = std / np.sqrt(n) if n > 0 else 0
        ci_95 = 1.96 * se
        cv = (std / mean * 100) if mean > 0 else 0
        return {
            'n': n,
            'mean': mean,
            'std': std,
            'median': median,
            'q1': q1,
            'q3': q3,
            'iqr': iqr,
            'ci_95': ci_95,
            'min': series.min(),
            'max': series.max(),
            'cv': cv,
        }

    metrics = ['area', 'perimeter', 'equiv_diameter', 'circularity',
               'solidity', 'aspect_ratio', 'eccentricity', 'roundness']

    summary = {metric: get_stats(df[metric]) for metric in metrics}
    summary['spatial'] = spatial
    summary['cell_count'] = len(df)

    return summary


def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return b64


def generate_image_panel(img: np.ndarray, masks: np.ndarray) -> str:
    """Generate the image comparison panel."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Original
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Overlay
    axes[1].imshow(img)
    mask_overlay = np.ma.masked_where(masks == 0, masks)
    np.random.seed(42)
    cmap = plt.cm.colors.ListedColormap(np.random.rand(masks.max() + 1, 3))
    cmap.set_bad(alpha=0)
    axes[1].imshow(mask_overlay, cmap=cmap, alpha=0.5)
    axes[1].set_title(f'Segmentation ({masks.max()} cells)')
    axes[1].axis('off')

    # Outlines
    axes[2].imshow(img)
    edges = np.zeros_like(masks, dtype=bool)
    for label in range(1, masks.max() + 1):
        cell = masks == label
        eroded = ndimage.binary_erosion(cell)
        edges |= cell & ~eroded
    edges_rgba = np.zeros((*masks.shape, 4))
    edges_rgba[edges] = [1, 0, 0, 1]
    axes[2].imshow(edges_rgba)
    axes[2].set_title('Cell Boundaries')
    axes[2].axis('off')

    plt.tight_layout()
    return fig_to_base64(fig)


def generate_size_distributions(df: pd.DataFrame) -> str:
    """Generate size distribution plots."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    metrics = [
        ('area', 'Area (px²)', axes[0, 0]),
        ('equiv_diameter', 'Equivalent Diameter (px)', axes[0, 1]),
        ('perimeter', 'Perimeter (px)', axes[0, 2]),
    ]

    for metric, label, ax in metrics:
        data = df[metric]
        ax.hist(data, bins=30, density=True, alpha=0.7, color='steelblue', edgecolor='white')

        # KDE overlay
        if len(data) > 1:
            kde_x = np.linspace(data.min(), data.max(), 100)
            kde = stats.gaussian_kde(data)
            ax.plot(kde_x, kde(kde_x), 'r-', lw=2, label='KDE')

        ax.axvline(data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.1f}')
        ax.axvline(data.median(), color='green', linestyle=':', label=f'Median: {data.median():.1f}')
        ax.set_xlabel(label)
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)

    # Box plots
    for i, (metric, label) in enumerate([('area', 'Area'), ('equiv_diameter', 'Diameter'), ('perimeter', 'Perimeter')]):
        ax = axes[1, i]
        bp = ax.boxplot(df[metric], vert=True, patch_artist=True)
        bp['boxes'][0].set_facecolor('steelblue')
        bp['boxes'][0].set_alpha(0.7)
        ax.set_ylabel(label)

        # Add statistics text
        stats_text = f"μ={df[metric].mean():.1f}\nσ={df[metric].std():.1f}\nn={len(df)}"
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=8,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Size Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_shape_analysis(df: pd.DataFrame) -> str:
    """Generate shape analysis plots."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    # Histograms for shape metrics
    shape_metrics = [
        ('circularity', 'Circularity', axes[0, 0]),
        ('aspect_ratio', 'Aspect Ratio', axes[0, 1]),
        ('solidity', 'Solidity', axes[0, 2]),
    ]

    for metric, label, ax in shape_metrics:
        data = df[metric]
        ax.hist(data, bins=30, density=True, alpha=0.7, color='coral', edgecolor='white')
        ax.axvline(data.mean(), color='red', linestyle='--', lw=2)
        ax.set_xlabel(label)
        ax.set_ylabel('Density')
        ax.set_title(f'{label}\nμ={data.mean():.3f} ± {data.std():.3f}')

    # Scatter: Circularity vs Area
    ax = axes[1, 0]
    scatter = ax.scatter(df['area'], df['circularity'], c=df['solidity'],
                         cmap='viridis', alpha=0.6, s=20)
    ax.set_xlabel('Area (px²)')
    ax.set_ylabel('Circularity')
    ax.set_title('Circularity vs Area')
    plt.colorbar(scatter, ax=ax, label='Solidity')

    # Scatter: Aspect Ratio vs Area
    ax = axes[1, 1]
    scatter = ax.scatter(df['area'], df['aspect_ratio'], c=df['eccentricity'],
                         cmap='plasma', alpha=0.6, s=20)
    ax.set_xlabel('Area (px²)')
    ax.set_ylabel('Aspect Ratio')
    ax.set_title('Aspect Ratio vs Area')
    plt.colorbar(scatter, ax=ax, label='Eccentricity')

    # Eccentricity vs Roundness
    ax = axes[1, 2]
    ax.scatter(df['eccentricity'], df['roundness'], c=df['area'],
               cmap='coolwarm', alpha=0.6, s=20)
    ax.set_xlabel('Eccentricity')
    ax.set_ylabel('Roundness')
    ax.set_title('Shape Space')

    plt.suptitle('Shape Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_spatial_analysis(df: pd.DataFrame, masks: np.ndarray, spatial: dict) -> str:
    """Generate spatial distribution analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Density heatmap
    ax = axes[0]
    heatmap = np.zeros(masks.shape, dtype=float)
    for _, row in df.iterrows():
        y, x = int(row['centroid_y']), int(row['centroid_x'])
        heatmap[max(0, y-10):min(masks.shape[0], y+10),
                max(0, x-10):min(masks.shape[1], x+10)] += 1
    heatmap = ndimage.gaussian_filter(heatmap, sigma=10)
    im = ax.imshow(heatmap, cmap='hot')
    ax.set_title('Cell Density Heatmap')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Local density')

    # Centroid positions
    ax = axes[1]
    ax.scatter(df['centroid_x'], df['centroid_y'], s=10, alpha=0.5, c='blue')
    ax.set_xlim(0, masks.shape[1])
    ax.set_ylim(masks.shape[0], 0)
    ax.set_aspect('equal')
    ax.set_title('Cell Centroids')
    ax.set_xlabel('X (px)')
    ax.set_ylabel('Y (px)')

    # Nearest neighbor distance histogram
    ax = axes[2]
    if len(spatial['nn_distances']) > 0:
        nn = spatial['nn_distances']
        ax.hist(nn, bins=30, density=True, alpha=0.7, color='teal', edgecolor='white', label='Observed')

        # Expected NN distance for random Poisson distribution
        if spatial['expected_nn'] > 0:
            ax.axvline(spatial['expected_nn'], color='red', linestyle='--', lw=2,
                      label=f'Expected (random): {spatial["expected_nn"]:.1f}')
        ax.axvline(spatial['nn_mean'], color='green', linestyle='-', lw=2,
                  label=f'Observed mean: {spatial["nn_mean"]:.1f}')
        ax.legend(fontsize=8)
    ax.set_xlabel('Nearest Neighbor Distance (px)')
    ax.set_ylabel('Density')
    ax.set_title(f'NN Distribution (R={spatial["dispersion_index"]:.2f})')

    plt.suptitle('Spatial Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_correlation_matrix(df: pd.DataFrame) -> str:
    """Generate metric correlation heatmap."""
    metrics = ['area', 'perimeter', 'equiv_diameter', 'circularity',
               'solidity', 'aspect_ratio', 'eccentricity', 'roundness']

    corr = df[metrics].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)

    # Add labels
    ax.set_xticks(range(len(metrics)))
    ax.set_yticks(range(len(metrics)))
    ax.set_xticklabels([m.replace('_', '\n') for m in metrics], fontsize=8)
    ax.set_yticklabels(metrics, fontsize=8)

    # Add correlation values
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            color = 'white' if abs(corr.iloc[i, j]) > 0.5 else 'black'
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center',
                   color=color, fontsize=8)

    plt.colorbar(im, ax=ax, label='Correlation')
    ax.set_title('Metric Correlations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig_to_base64(fig)


def render_html(image_name: str, img: np.ndarray, masks: np.ndarray,
                df: pd.DataFrame, summary: dict, figures: dict) -> str:
    """Render the complete HTML report."""

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Format summary statistics table
    def format_stat(s):
        return f"{s['mean']:.2f} ± {s['std']:.2f} (95% CI: ±{s['ci_95']:.2f})"

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Segmentation Analysis Report - {image_name}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .report {{ background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; margin-bottom: 20px; }}
        h2 {{ color: #34495e; margin: 30px 0 15px 0; padding-bottom: 8px; border-bottom: 1px solid #eee; }}
        .header-info {{ color: #666; font-size: 0.9em; margin-bottom: 20px; }}
        .summary-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px; }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-card .value {{ font-size: 2.5em; font-weight: bold; }}
        .metric-card .label {{ font-size: 0.9em; opacity: 0.9; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 0.9em;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
            color: #2c3e50;
        }}
        tr:hover {{ background: #f8f9fa; }}
        .figure {{ margin: 20px 0; text-align: center; }}
        .figure img {{ max-width: 100%; height: auto; border-radius: 4px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
        .stat-box {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 6px;
            text-align: center;
            border-left: 4px solid #3498db;
        }}
        .stat-box .value {{ font-size: 1.5em; font-weight: bold; color: #2c3e50; }}
        .stat-box .label {{ font-size: 0.8em; color: #666; }}
        .section {{ margin-bottom: 40px; }}
        .interpretation {{
            background: #e8f4f8;
            padding: 15px;
            border-radius: 6px;
            margin: 15px 0;
            border-left: 4px solid #17a2b8;
        }}
        .data-table {{ overflow-x: auto; }}
        @media print {{
            body {{ background: white; }}
            .report {{ box-shadow: none; }}
        }}
    </style>
</head>
<body>
    <div class="report">
        <h1>Segmentation Analysis Report</h1>
        <div class="header-info">
            <strong>Image:</strong> {image_name} |
            <strong>Generated:</strong> {timestamp} |
            <strong>Dimensions:</strong> {img.shape[1]} × {img.shape[0]} px
        </div>

        <div class="summary-grid">
            <div class="metric-card">
                <div class="value">{summary['cell_count']}</div>
                <div class="label">Total Cells Detected</div>
            </div>
            <div class="metric-card" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);">
                <div class="value">{summary['spatial']['coverage']:.1f}%</div>
                <div class="label">Image Coverage</div>
            </div>
        </div>

        <div class="section">
            <h2>Image Overview</h2>
            <div class="figure">
                <img src="data:image/png;base64,{figures['image_panel']}" alt="Image Panel">
            </div>
        </div>

        <div class="section">
            <h2>Summary Statistics</h2>
            <div class="stats-grid">
                <div class="stat-box">
                    <div class="value">{summary['area']['mean']:.1f}</div>
                    <div class="label">Mean Area (px²)</div>
                </div>
                <div class="stat-box">
                    <div class="value">{summary['equiv_diameter']['mean']:.1f}</div>
                    <div class="label">Mean Diameter (px)</div>
                </div>
                <div class="stat-box">
                    <div class="value">{summary['circularity']['mean']:.3f}</div>
                    <div class="label">Mean Circularity</div>
                </div>
                <div class="stat-box">
                    <div class="value">{summary['spatial']['dispersion_index']:.2f}</div>
                    <div class="label">Dispersion Index (R)</div>
                </div>
            </div>

            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Mean ± SD</th>
                        <th>Median (IQR)</th>
                        <th>95% CI</th>
                        <th>Range</th>
                        <th>CV%</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Area (px²)</strong></td>
                        <td>{summary['area']['mean']:.2f} ± {summary['area']['std']:.2f}</td>
                        <td>{summary['area']['median']:.2f} ({summary['area']['iqr']:.2f})</td>
                        <td>±{summary['area']['ci_95']:.2f}</td>
                        <td>{summary['area']['min']:.1f} - {summary['area']['max']:.1f}</td>
                        <td>{summary['area']['cv']:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Diameter (px)</strong></td>
                        <td>{summary['equiv_diameter']['mean']:.2f} ± {summary['equiv_diameter']['std']:.2f}</td>
                        <td>{summary['equiv_diameter']['median']:.2f} ({summary['equiv_diameter']['iqr']:.2f})</td>
                        <td>±{summary['equiv_diameter']['ci_95']:.2f}</td>
                        <td>{summary['equiv_diameter']['min']:.1f} - {summary['equiv_diameter']['max']:.1f}</td>
                        <td>{summary['equiv_diameter']['cv']:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Perimeter (px)</strong></td>
                        <td>{summary['perimeter']['mean']:.2f} ± {summary['perimeter']['std']:.2f}</td>
                        <td>{summary['perimeter']['median']:.2f} ({summary['perimeter']['iqr']:.2f})</td>
                        <td>±{summary['perimeter']['ci_95']:.2f}</td>
                        <td>{summary['perimeter']['min']:.1f} - {summary['perimeter']['max']:.1f}</td>
                        <td>{summary['perimeter']['cv']:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Circularity</strong></td>
                        <td>{summary['circularity']['mean']:.3f} ± {summary['circularity']['std']:.3f}</td>
                        <td>{summary['circularity']['median']:.3f} ({summary['circularity']['iqr']:.3f})</td>
                        <td>±{summary['circularity']['ci_95']:.3f}</td>
                        <td>{summary['circularity']['min']:.3f} - {summary['circularity']['max']:.3f}</td>
                        <td>{summary['circularity']['cv']:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Solidity</strong></td>
                        <td>{summary['solidity']['mean']:.3f} ± {summary['solidity']['std']:.3f}</td>
                        <td>{summary['solidity']['median']:.3f} ({summary['solidity']['iqr']:.3f})</td>
                        <td>±{summary['solidity']['ci_95']:.3f}</td>
                        <td>{summary['solidity']['min']:.3f} - {summary['solidity']['max']:.3f}</td>
                        <td>{summary['solidity']['cv']:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Aspect Ratio</strong></td>
                        <td>{summary['aspect_ratio']['mean']:.3f} ± {summary['aspect_ratio']['std']:.3f}</td>
                        <td>{summary['aspect_ratio']['median']:.3f} ({summary['aspect_ratio']['iqr']:.3f})</td>
                        <td>±{summary['aspect_ratio']['ci_95']:.3f}</td>
                        <td>{summary['aspect_ratio']['min']:.3f} - {summary['aspect_ratio']['max']:.3f}</td>
                        <td>{summary['aspect_ratio']['cv']:.1f}%</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="section">
            <h2>Size Distributions</h2>
            <div class="figure">
                <img src="data:image/png;base64,{figures['size_dist']}" alt="Size Distributions">
            </div>
        </div>

        <div class="section">
            <h2>Shape Analysis</h2>
            <div class="interpretation">
                <strong>Interpretation Guide:</strong>
                Circularity = 1.0 indicates perfect circles; lower values indicate irregular shapes.
                Solidity measures how convex the cells are (1.0 = fully convex).
                Aspect ratio > 1 indicates elongated cells.
            </div>
            <div class="figure">
                <img src="data:image/png;base64,{figures['shape_analysis']}" alt="Shape Analysis">
            </div>
        </div>

        <div class="section">
            <h2>Spatial Distribution</h2>
            <div class="interpretation">
                <strong>Dispersion Index (R):</strong>
                R &lt; 1 suggests clustering, R ≈ 1 indicates random distribution, R &gt; 1 suggests uniform/regular spacing.
                <br><strong>Current R = {summary['spatial']['dispersion_index']:.2f}</strong>
                ({
                    'clustered distribution' if summary['spatial']['dispersion_index'] < 0.8 else
                    'approximately random distribution' if summary['spatial']['dispersion_index'] < 1.2 else
                    'uniform/regular distribution'
                })
            </div>
            <div class="figure">
                <img src="data:image/png;base64,{figures['spatial_analysis']}" alt="Spatial Analysis">
            </div>
        </div>

        <div class="section">
            <h2>Metric Correlations</h2>
            <div class="figure">
                <img src="data:image/png;base64,{figures['correlation']}" alt="Correlation Matrix">
            </div>
        </div>

        <div class="section">
            <h2>Raw Data (First 20 Cells)</h2>
            <div class="data-table">
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Area</th>
                            <th>Diameter</th>
                            <th>Perimeter</th>
                            <th>Circularity</th>
                            <th>Solidity</th>
                            <th>Aspect Ratio</th>
                        </tr>
                    </thead>
                    <tbody>
'''

    # Add first 20 rows of data
    for _, row in df.head(20).iterrows():
        html += f'''                        <tr>
                            <td>{int(row['id'])}</td>
                            <td>{row['area']:.1f}</td>
                            <td>{row['equiv_diameter']:.2f}</td>
                            <td>{row['perimeter']:.1f}</td>
                            <td>{row['circularity']:.3f}</td>
                            <td>{row['solidity']:.3f}</td>
                            <td>{row['aspect_ratio']:.3f}</td>
                        </tr>
'''

    html += '''                    </tbody>
                </table>
            </div>
        </div>

        <div style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #eee; color: #666; font-size: 0.8em; text-align: center;">
            Generated by Particle Segmentation Pipeline using Cellpose
        </div>
    </div>
</body>
</html>'''

    return html


def generate_report(image_path: str, masks_path: str = None,
                    output_path: str = None) -> str:
    """
    Generate comprehensive HTML analysis report.

    Args:
        image_path: Path to original image
        masks_path: Path to masks.npy (default: output/masks.npy)
        output_path: Output HTML path (default: output/report.html)

    Returns:
        Path to generated report
    """
    image_path = Path(image_path)

    if masks_path is None:
        masks_path = Path('output/masks.npy')
    else:
        masks_path = Path(masks_path)

    if output_path is None:
        output_path = Path('output/report.html')
    else:
        output_path = Path(output_path)

    print(f"Loading image: {image_path}")
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    print(f"Loading masks: {masks_path}")
    masks = np.load(masks_path)

    print("Computing metrics...")
    df = compute_all_metrics(masks)

    print("Computing spatial metrics...")
    spatial = compute_spatial_metrics(df, masks)

    print("Computing summary statistics...")
    summary = compute_summary_stats(df, spatial)

    print("Generating figures...")
    figures = {
        'image_panel': generate_image_panel(img, masks),
        'size_dist': generate_size_distributions(df),
        'shape_analysis': generate_shape_analysis(df),
        'spatial_analysis': generate_spatial_analysis(df, masks, spatial),
        'correlation': generate_correlation_matrix(df),
    }

    print("Rendering HTML report...")
    html = render_html(image_path.name, img, masks, df, summary, figures)

    print(f"Saving report to: {output_path}")
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html)

    # Also save full metrics CSV
    csv_path = output_path.with_suffix('.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved metrics CSV to: {csv_path}")

    return str(output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate segmentation analysis report")
    parser.add_argument("image", help="Path to original image")
    parser.add_argument("-m", "--masks", default="output/masks.npy",
                        help="Path to masks.npy file")
    parser.add_argument("-o", "--output", default="output/report.html",
                        help="Output HTML file path")

    args = parser.parse_args()

    report_path = generate_report(
        image_path=args.image,
        masks_path=args.masks,
        output_path=args.output
    )

    print(f"\nReport generated: {report_path}")
    print("Open in a web browser to view.")
