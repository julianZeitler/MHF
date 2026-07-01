"""Energy-landscape plotting for the 2-D Hopfield experiments.

Row-major convention (matching ``hopfield.ModernHopfield``): patterns ``X`` have
shape ``(N, 2)`` and trajectories ``(T, 2)``.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt


def _make_grid(X: torch.Tensor, beta: float, xlim, ylim, res: int = 300,
               mode: str = "dot"):
    xs = np.linspace(*xlim, res)
    ys = np.linspace(*ylim, res)
    xx, yy = np.meshgrid(xs, ys)
    xi_grid = torch.tensor(
        np.stack([xx.ravel(), yy.ravel()], axis=1), dtype=torch.float64
    )                                                     # (res², 2)
    N = X.shape[0]
    Xd = X.double()
    xi_norm_sq = (xi_grid ** 2).sum(dim=1)                # (res²,)

    if mode == "euclidean":
        b = -0.5 * (Xd ** 2).sum(dim=1)                   # (N,)
        z = Xd @ xi_grid.T + b[:, None]                   # (N, res²)
        lse_tilde = (1 / beta) * torch.logsumexp(beta * z, dim=0)
        E = 0.5 * xi_norm_sq - lse_tilde
        return xs, ys, (-lse_tilde).reshape(res, res).numpy(), E.reshape(res, res).numpy()
    else:
        M = Xd.norm(dim=1).max()
        z = Xd @ xi_grid.T                                # (N, res²)
        lse = (1 / beta) * torch.logsumexp(beta * z, dim=0)
        E = (-lse
             + 0.5 * xi_norm_sq
             + (1 / beta) * torch.log(torch.tensor(float(N), dtype=torch.float64))
             + 0.5 * M ** 2)
        return xs, ys, (-lse).reshape(res, res).numpy(), E.reshape(res, res).numpy()


def _energy_grid(X, beta, xlim, ylim, res=300, mode="dot"):
    xs, ys, _, E = _make_grid(X, beta, xlim, ylim, res, mode=mode)
    return xs, ys, E


def energy_point(xi: torch.Tensor, X: torch.Tensor, beta: float,
                 mode: str = "dot") -> float:
    xi = xi.double()
    X = X.double()
    if mode == "euclidean":
        b = -0.5 * (X ** 2).sum(dim=1)
        z = X @ xi + b
        lse_tilde = (1 / beta) * torch.logsumexp(beta * z, dim=0)
        return (0.5 * (xi @ xi) - lse_tilde).item()
    else:
        N = X.shape[0]
        M = X.norm(dim=1).max()
        z = X @ xi
        lse = (1 / beta) * torch.logsumexp(beta * z, dim=0)
        return (-lse
                + 0.5 * (xi @ xi)
                + (1 / beta) * torch.log(torch.tensor(float(N), dtype=torch.float64))
                + 0.5 * M ** 2).item()


def _draw_patterns(ax, X, connect_patterns):
    if connect_patterns:
        ax.plot(X[:, 0].numpy(), X[:, 1].numpy(), "k-", linewidth=2.0,
                label="patterns", zorder=3)
    ax.scatter(X[:, 0].numpy(), X[:, 1].numpy(), c="k", s=8, zorder=3,
               label="patterns" if not connect_patterns else None)


def plot_2d(
    X: torch.Tensor,
    traj_on: torch.Tensor,
    traj_off: torch.Tensor,
    beta: float,
    xlim=(-1.5, 3.5),
    ylim=(-2.5, 3.5),
    save_path: str = "energy_2d.png",
    mode: str = "dot",
    connect_patterns: bool = True,
):
    xs, ys, E = _energy_grid(X, beta, xlim, ylim, mode=mode)

    fig, ax = plt.subplots(figsize=(7, 6))

    cf = ax.contourf(xs, ys, E, levels=40, cmap="Blues_r", alpha=0.8)
    fig.colorbar(cf, ax=ax, label=r"$E(\xi)$", shrink=0.85)
    ax.contour(xs, ys, E, levels=20, colors="steelblue", linewidths=0.4, alpha=0.4)

    _draw_patterns(ax, X, connect_patterns)

    # Trajectories (red) — legend entry on first trajectory only
    for i, traj in enumerate([traj_on, traj_off]):
        t = traj.numpy()
        ax.plot(t[:, 0], t[:, 1], "r-", linewidth=1.6, zorder=5,
                label="trajectories" if i == 0 else None)
        ax.scatter(t[0, 0], t[0, 1], c="red", s=70, marker="o", zorder=6)
        ax.scatter(t[-1, 0], t[-1, 1], c="darkred", s=90, marker="*", zorder=6)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"$\xi_1$")
    ax.set_ylabel(r"$\xi_2$")
    mode_label = "Euclidean" if mode == "euclidean" else "dot-product"
    ax.set_title(f"Energy landscape & dynamics ({mode_label}, " + r"$\beta$=" + f"{beta})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


def plot_walks(
    X: torch.Tensor,
    beta: float,
    walks: list[tuple[str, torch.Tensor, str]],
    xlim,
    ylim,
    save_path: str = "walks_2d.png",
    mode: str = "dot",
    connect_patterns: bool = True,
    title: str | None = None,
):
    """Overlay one or more walk trajectories on the energy landscape.

    ``walks`` is a list of ``(label, traj (T, 2), color)``. Start points are drawn
    as circles, end points as stars.
    """
    xs, ys, E = _energy_grid(X, beta, xlim, ylim, mode=mode)

    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(xs, ys, E, levels=40, cmap="Blues_r", alpha=0.8)
    fig.colorbar(cf, ax=ax, label=r"$E(\xi)$", shrink=0.85)
    ax.contour(xs, ys, E, levels=20, colors="steelblue", linewidths=0.4, alpha=0.4)

    _draw_patterns(ax, X, connect_patterns)

    for label, traj, color in walks:
        t = traj.numpy()
        ax.plot(t[:, 0], t[:, 1], "-", color=color, linewidth=1.8, zorder=5, label=label)
        ax.scatter(t[0, 0], t[0, 1], c=color, s=70, marker="o", edgecolors="k",
                   linewidths=0.5, zorder=6)
        ax.scatter(t[-1, 0], t[-1, 1], c=color, s=110, marker="*", edgecolors="k",
                   linewidths=0.5, zorder=6)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"$\xi_1$")
    ax.set_ylabel(r"$\xi_2$")
    mode_label = "Euclidean" if mode == "euclidean" else "dot-product"
    ax.set_title(title or f"On-manifold walks ({mode_label}, " + r"$\beta$=" + f"{beta})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


def plot_lse(
    X: torch.Tensor,
    beta: float,
    xlim=(-1.5, 3.5),
    ylim=(-2.5, 3.5),
    save_path: str = "lse_2d.png",
    mode: str = "dot",
    connect_patterns: bool = True,
):
    xs, ys, LSE, _ = _make_grid(X, beta, xlim, ylim, mode=mode)

    fig, ax = plt.subplots(figsize=(7, 6))

    if mode == "euclidean":
        cb_label = r"$-\widetilde{\mathrm{lse}}(\xi)$"
        title = r"$-\widetilde{\mathrm{lse}}(\beta,\, X^\top\xi + b)$"
    else:
        cb_label = r"$-\mathrm{lse}(\beta,\, X^\top\xi)$"
        title = r"$-\mathrm{lse}(\beta, X^\top\xi)$"

    cf = ax.contourf(xs, ys, LSE, levels=40, cmap="Blues_r", alpha=0.8)
    fig.colorbar(cf, ax=ax, label=cb_label, shrink=0.85)
    ax.contour(xs, ys, LSE, levels=20, colors="steelblue", linewidths=0.4, alpha=0.4)

    _draw_patterns(ax, X, connect_patterns)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"$\xi_1$")
    ax.set_ylabel(r"$\xi_2$")
    ax.set_title(title + f"  ($\\beta$={beta})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


def plot_1d(
    X: torch.Tensor,
    t_vals: torch.Tensor,
    beta: float,
    save_path: str = "energy_1d.png",
    xlabel: str = "$t$ (line parameter)",
    title: str = "Energy along the line",
    mode: str = "dot",
    X_eval: torch.Tensor = None,
):
    if X_eval is None:
        X_eval = X
    energies = [energy_point(X_eval[i], X, beta, mode=mode) for i in range(X_eval.shape[0])]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_vals.numpy(), energies, color="steelblue", linewidth=2.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$E(\xi)$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()
