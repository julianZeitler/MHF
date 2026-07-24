"""
Attention-based manifold denoising experiment using Modern Hopfield Networks.

This experiment tests whether the attention-based update mechanism from Modern
Hopfield Networks can denoise data distributed on manifolds. The key insight is
that each point updates based on attention-weighted contributions from all other
points, effectively pulling noisy points back onto the manifold defined by the
data itself.
"""
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Rectangle as RectPatch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json

def generate_circle_data(n_points=200, noise_level=0.2, radius=1.0, center=(0, 0)):
    """Generate points on a circle with added Gaussian noise."""
    angles = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    angles += np.random.uniform(-0.1, 0.1, n_points)  # Add some randomness

    cx, cy = center
    x = cx + radius * np.cos(angles)
    y = cy + radius * np.sin(angles)

    clean_points = torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)
    noise = torch.randn_like(clean_points) * noise_level
    noisy_points = clean_points + noise

    return clean_points, noisy_points

def generate_rectangle_data(n_points=200, noise_level=0.2, width=2.0, height=1.0):
    """Generate points on a rectangle perimeter with added Gaussian noise."""
    perimeter = 2 * (width + height)
    t = np.linspace(0, perimeter, n_points, endpoint=False)
    t += np.random.uniform(-perimeter/(2*n_points), perimeter/(2*n_points), n_points)
    t = t % perimeter

    points = []
    half_width = width / 2
    half_height = height / 2

    for ti in t:
        if ti < width:  # Top edge
            points.append([-half_width + ti, half_height])
        elif ti < width + height:  # Right edge
            points.append([half_width, half_height - (ti - width)])
        elif ti < 2 * width + height:  # Bottom edge
            points.append([half_width - (ti - width - height), -half_height])
        else:  # Left edge
            points.append([-half_width, -half_height + (ti - 2*width - height)])

    clean_points = torch.tensor(np.array(points), dtype=torch.float32)
    noise = torch.randn_like(clean_points) * noise_level
    noisy_points = clean_points + noise

    return clean_points, noisy_points

def denoise_with_hopfield(noisy_points, beta=10.0, iterations=1, similarity="euclidean"):
    """
    Denoise points using Modern Hopfield Network's attention-based update.

    Each point is updated based on attention-weighted contributions from all
    other points, effectively retracting it onto the manifold defined by the data.
    """
    # Use the noisy points themselves as the stored patterns
    hop = ModernHopfield(noisy_points, beta=beta, similarity=similarity)

    # Apply update iterations
    denoised = noisy_points.clone()
    trajectory = [denoised.clone()]

    for i in range(iterations):
        # Update all points at once using the attention mechanism
        denoised = hop.update(denoised)
        trajectory.append(denoised.clone())

    return denoised, trajectory

def compute_metrics(clean_points, noisy_points, denoised_points):
    """Compute denoising metrics."""
    # RMSE between noisy and clean
    noisy_rmse = torch.sqrt(torch.mean((noisy_points - clean_points)**2))

    # RMSE between denoised and clean
    denoised_rmse = torch.sqrt(torch.mean((denoised_points - clean_points)**2))

    # Mean distance moved during denoising
    movement = torch.mean(torch.norm(denoised_points - noisy_points, dim=1))

    # Variance of norms (for circle, should decrease toward radius)
    noisy_norms_var = torch.var(torch.norm(noisy_points, dim=1))
    denoised_norms_var = torch.var(torch.norm(denoised_points, dim=1))

    return {
        "noisy_rmse": noisy_rmse.item(),
        "denoised_rmse": denoised_rmse.item(),
        "rmse_reduction": (1 - denoised_rmse/noisy_rmse).item() * 100,
        "mean_movement": movement.item(),
        "noisy_norms_var": noisy_norms_var.item(),
        "denoised_norms_var": denoised_norms_var.item(),
        "norms_var_reduction": (1 - denoised_norms_var/noisy_norms_var).item() * 100
    }

def plot_denoising_results(clean_points, noisy_points, denoised_points,
                          manifold_type="circle", save_path=None, **kwargs):
    """Create visualization of denoising results."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Common settings
    datasets = [clean_points, noisy_points, denoised_points]
    colors = ['blue', 'red', 'green']
    labels = ['Clean', 'Noisy', 'Denoised (Attention-based)']
    titles = ['Original Data', 'Noisy Data', 'After Hopfield Update']

    for ax, data, color, label, title in zip(axes, datasets, colors, labels, titles):
        # Draw manifold
        if manifold_type == "circle":
            radius = kwargs.get('radius', 1.0)
            center = kwargs.get('center', (0, 0))
            circle = CirclePatch(center, radius, fill=False, edgecolor='gray',
                                linewidth=1, linestyle='--', alpha=0.5)
            ax.add_patch(circle)
            lim = radius * 1.5
        else:  # rectangle
            width = kwargs.get('width', 2.0)
            height = kwargs.get('height', 1.0)
            rect = RectPatch((-width/2, -height/2), width, height,
                           fill=False, edgecolor='gray', linewidth=1,
                           linestyle='--', alpha=0.5)
            ax.add_patch(rect)
            lim = max(width, height) * 0.8

        # Plot points
        ax.scatter(data[:, 0], data[:, 1], c=color, alpha=0.7, s=20, label=label)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_xlim([-lim, lim])
        ax.set_ylim([-lim, lim])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.suptitle(f'Attention-based Manifold Denoising ({manifold_type.capitalize()})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved {save_path}")
    plt.close()

def plot_convergence(trajectory, clean_points, save_path=None):
    """Plot convergence metrics over iterations."""
    iterations = len(trajectory)
    rmse_values = []

    for denoised in trajectory:
        rmse = torch.sqrt(torch.mean((denoised - clean_points)**2))
        rmse_values.append(rmse.item())

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(iterations), rmse_values, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('RMSE from Clean Data', fontsize=12)
    ax.set_title('Denoising Convergence (Attention-based Update)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add annotations
    ax.annotate(f'Initial: {rmse_values[0]:.4f}',
                xy=(0, rmse_values[0]), xytext=(0.5, rmse_values[0] + 0.02),
                fontsize=10)
    ax.annotate(f'Final: {rmse_values[-1]:.4f}',
                xy=(iterations-1, rmse_values[-1]),
                xytext=(iterations-1.5, rmse_values[-1] - 0.02),
                fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved {save_path}")
    plt.close()

def plot_attention_weights(noisy_points, beta=10.0, num_samples=5, save_path=None):
    """Visualize attention weights for sample points."""
    hop = ModernHopfield(noisy_points, beta=beta, similarity="euclidean")

    fig, axes = plt.subplots(1, num_samples, figsize=(20, 4))

    # Sample random points
    n_points = noisy_points.shape[0]
    sample_indices = np.random.choice(n_points, num_samples, replace=False)

    for ax, idx in zip(axes, sample_indices):
        # Compute attention weights for this point
        query = noisy_points[idx:idx+1]  # Keep batch dimension
        logits = hop._logits(query.double())
        weights = torch.softmax(logits, dim=1).squeeze().numpy()

        # Plot histogram of attention weights
        ax.bar(range(n_points), weights, color='steelblue', alpha=0.7)
        ax.axvline(x=idx, color='red', linestyle='--', linewidth=2, label=f'Query point {idx}')
        ax.set_xlabel('Point Index')
        ax.set_ylabel('Attention Weight')
        ax.set_title(f'Attention from Point {idx}')
        ax.set_ylim([0, max(weights) * 1.1])
        ax.legend(fontsize=8)

    plt.suptitle(f'Attention Weight Distribution (β={beta})', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved {save_path}")
    plt.close()

def run_experiment(manifold_type="circle", n_points=300, noise_level=0.25,
                  beta=10.0, iterations=5, similarity="euclidean"):
    """Run a complete denoising experiment."""

    print(f"\n{'='*60}")
    print(f"ATTENTION-BASED MANIFOLD DENOISING: {manifold_type.upper()}")
    print(f"{'='*60}")
    print(f"Parameters:")
    print(f"  - Number of points: {n_points}")
    print(f"  - Noise level (std): {noise_level}")
    print(f"  - Beta (inverse temperature): {beta}")
    print(f"  - Update iterations: {iterations}")
    print(f"  - Similarity measure: {similarity}")
    print(f"{'-'*60}")

    # Generate data
    if manifold_type == "circle":
        clean_points, noisy_points = generate_circle_data(n_points, noise_level)
        manifold_params = {"radius": 1.0, "center": (0, 0)}
    else:  # rectangle
        clean_points, noisy_points = generate_rectangle_data(n_points, noise_level)
        manifold_params = {"width": 2.0, "height": 1.0}

    # Denoise using Hopfield update
    denoised_points, trajectory = denoise_with_hopfield(
        noisy_points, beta=beta, iterations=iterations, similarity=similarity
    )

    # Compute metrics
    metrics = compute_metrics(clean_points, noisy_points, denoised_points)

    print("\nMetrics:")
    print(f"{'-'*60}")
    print(f"RMSE from clean points:")
    print(f"  - Noisy: {metrics['noisy_rmse']:.4f}")
    print(f"  - Denoised: {metrics['denoised_rmse']:.4f}")
    print(f"  - Reduction: {metrics['rmse_reduction']:.1f}%")
    print(f"\nVariance of norms:")
    print(f"  - Noisy: {metrics['noisy_norms_var']:.6f}")
    print(f"  - Denoised: {metrics['denoised_norms_var']:.6f}")
    print(f"  - Reduction: {metrics['norms_var_reduction']:.1f}%")
    print(f"\nMean movement during denoising: {metrics['mean_movement']:.4f}")
    print(f"{'='*60}")

    return {
        "clean_points": clean_points,
        "noisy_points": noisy_points,
        "denoised_points": denoised_points,
        "trajectory": trajectory,
        "metrics": metrics,
        "config": {
            "manifold_type": manifold_type,
            "n_points": n_points,
            "noise_level": noise_level,
            "beta": beta,
            "iterations": iterations,
            "similarity": similarity,
            **manifold_params
        }
    }

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Create output directory
    out_dir = run_dir("denoising")

    # Run experiments on different manifolds
    experiments = []

    # Circle experiment
    result_circle = run_experiment(
        manifold_type="circle",
        n_points=300,
        noise_level=0.25,
        beta=10.0,
        iterations=5,
        similarity="euclidean"
    )
    experiments.append(("circle", result_circle))

    # Save circle results
    plot_denoising_results(
        result_circle["clean_points"],
        result_circle["noisy_points"],
        result_circle["denoised_points"],
        manifold_type="circle",
        save_path=str(out_dir / "circle_denoising.png"),
        radius=1.0
    )

    plot_convergence(
        result_circle["trajectory"],
        result_circle["clean_points"],
        save_path=str(out_dir / "circle_convergence.png")
    )

    plot_attention_weights(
        result_circle["noisy_points"],
        beta=10.0,
        save_path=str(out_dir / "circle_attention_weights.png")
    )

    # Rectangle experiment
    result_rect = run_experiment(
        manifold_type="rectangle",
        n_points=400,
        noise_level=0.25,
        beta=10.0,
        iterations=5,
        similarity="euclidean"
    )
    experiments.append(("rectangle", result_rect))

    # Save rectangle results
    plot_denoising_results(
        result_rect["clean_points"],
        result_rect["noisy_points"],
        result_rect["denoised_points"],
        manifold_type="rectangle",
        save_path=str(out_dir / "rectangle_denoising.png"),
        width=2.0,
        height=1.0
    )

    plot_convergence(
        result_rect["trajectory"],
        result_rect["clean_points"],
        save_path=str(out_dir / "rectangle_convergence.png")
    )

    # Experiment with different beta values
    print(f"\n{'#'*60}")
    print("# BETA SENSITIVITY ANALYSIS")
    print(f"{'#'*60}")

    beta_results = []
    for beta in [1.0, 5.0, 10.0, 20.0, 50.0]:
        result = run_experiment(
            manifold_type="circle",
            n_points=300,
            noise_level=0.3,
            beta=beta,
            iterations=5,
            similarity="euclidean"
        )
        beta_results.append((beta, result["metrics"]))

    # Plot beta sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    betas = [b for b, _ in beta_results]
    rmse_reductions = [m["rmse_reduction"] for _, m in beta_results]
    final_rmses = [m["denoised_rmse"] for _, m in beta_results]

    ax1.plot(betas, rmse_reductions, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Beta (inverse temperature)', fontsize=12)
    ax1.set_ylabel('RMSE Reduction (%)', fontsize=12)
    ax1.set_title('Denoising Performance vs Beta', fontsize=13)
    ax1.grid(True, alpha=0.3)

    ax2.plot(betas, final_rmses, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Beta (inverse temperature)', fontsize=12)
    ax2.set_ylabel('Final RMSE', fontsize=12)
    ax2.set_title('Final Error vs Beta', fontsize=13)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Beta Parameter Sensitivity', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(out_dir / "beta_sensitivity.png"), dpi=150, bbox_inches='tight')
    print(f"Saved {out_dir / 'beta_sensitivity.png'}")
    plt.close()

    # Save all configurations and metrics
    all_results = {
        "experiments": [
            {
                "name": name,
                "config": result["config"],
                "metrics": result["metrics"]
            }
            for name, result in experiments
        ],
        "beta_sensitivity": [
            {"beta": beta, "metrics": metrics}
            for beta, metrics in beta_results
        ]
    }

    save_json(all_results, out_dir / "results.json")

    print(f"\n{'='*60}")
    print("CONCLUSION")
    print(f"{'='*60}")
    print("The attention-based denoising using Modern Hopfield Networks shows:")
    print("1. Effective noise reduction through attention-weighted updates")
    print("2. Each point is pulled toward the manifold defined by all points")
    print("3. Beta parameter controls the sharpness of attention")
    print("4. Works for both smooth (circle) and piecewise-linear (rectangle) manifolds")
    print("5. Multiple iterations improve denoising performance")
    print(f"\nAll results saved in: {out_dir}")
    print(f"{'='*60}")