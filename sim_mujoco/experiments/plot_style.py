"""Shared figure style of the revision: colours per method, panel helpers, 300 DPI output.

All figures use English labels so that they render without a CJK font; the captions in the
report are Chinese.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path(__file__).resolve().parents[1] / "figures"
DPI = 300

# method label -> (display name, colour)
METHOD_STYLE = {
    "Original": ("Original (zero action)", "#6c757d"),
    "Numerical Opt.": ("Numerical Opt.", "#adb5bd"),
    "Same-Task CEM w/o Dist.": ("Same-task CEM w/o dist.", "#e9c46a"),
    "Same-Task CEM w/ Dist.": ("Same-task CEM w/ dist.", "#e76f51"),
    "PPO w/o Dist.": ("PPO w/o dist.", "#2a9d8f"),
    "PPO w/ Dist.": ("PPO w/ dist.", "#264653"),
}
METHOD_ORDER = list(METHOD_STYLE)
ROBUSTNESS_METHODS = ["Original", "Same-Task CEM w/o Dist.", "Same-Task CEM w/ Dist.", "PPO w/o Dist.", "PPO w/ Dist."]
FAILURE_COLOURS = {
    "joint_limit_reachability": "#264653",
    "transient_overshoot_or_oscillation": "#e76f51",
    "steady_state_bias": "#e9c46a",
    "slow_convergence_timeout": "#8ab17d",
    "divergence": "#b23a1e",
}
FAILURE_LABELS = {
    "joint_limit_reachability": "joint-limit reach",
    "transient_overshoot_or_oscillation": "overshoot / oscillation",
    "steady_state_bias": "steady-state bias",
    "slow_convergence_timeout": "slow convergence (timeout)",
    "divergence": "divergence",
}
REGION_LABELS = {"center": "Center", "left": "Left", "right": "Right", "edge": "Edge"}
SCALE_LABELS = {"0": "0x", "0.5": "0.5x", "1": "1.0x", "1.5": "1.5x", "2": "2.0x"}
SOURCE_LABELS = {
    "clean": "Clean",
    "visual@1.0": "Visual\nnoise only",
    "joint_zero_offset@1.0": "Joint zero-\noffset only",
    "link_length_error@1.0": "Link-length\nerror only",
    "exec_noise@1.0": "Ctrl / init.\nnoise only",
    "composite@1.0": "Composite\n(all)",
}


def scale_label(scale: float) -> str:
    return SCALE_LABELS.get(f"{scale:g}", f"{scale:g}x")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 110,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.color": "#dfe6ec",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis)
    ax.grid(False, axis="x" if grid_axis == "y" else "y")


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def band(ax, x, mean, std, colour, label=None, line=True, alpha: float = 0.18, **kwargs):
    """mean line with a +-std shaded band; the band is skipped where std is not finite."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if np.isfinite(std).all():
        ax.fill_between(x, mean - std, mean + std, color=colour, alpha=alpha, linewidth=0)
    if line:
        ax.plot(x, mean, color=colour, label=label, **kwargs)
