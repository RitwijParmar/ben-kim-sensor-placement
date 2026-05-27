"""Toy uncertainty-aware barrier sensor placement simulation.

This script intentionally implements a simplified model inspired by
Kim et al., "Near-optimal Sensor Placement for Detecting Stochastic
Target Trajectories in Barrier Coverage Systems." It preserves set-based
detection failure and greedy placement, but it does not reproduce the
paper's exact Cox line process, INLA intensity estimation, or nonlinear
refinement pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Config:
    seed: int = 17
    n_train: int = 450
    n_test: int = 1400
    n_candidates: int = 81
    n_risk_samples: int = 64
    n_eval_samples: int = 24
    k_sensors: int = 5
    y_min: float = -10.0
    y_max: float = 10.0
    theta_clip: float = 0.95
    sigma_s0: float = 0.10
    sigma_theta0: float = 0.015
    alpha_train: float = 0.42
    beta_train: float = 0.045
    sensor_range: float = 1.65
    p_max: float = 0.86
    output_dir: str = "results"


@dataclass
class Trajectories:
    """Representation l = [s, theta] plus drift proxy d."""

    s: np.ndarray
    theta: np.ndarray
    drift_proxy: np.ndarray

    @property
    def values(self) -> np.ndarray:
        return np.column_stack([self.s, self.theta])


def generate_trajectories(n: int, rng: np.random.Generator, cfg: Config) -> Trajectories:
    """Generate latent linear trajectories crossing x=0 at y=s.

    The mixture creates nonuniform traffic corridors so greedy placement has
    meaningful modes to exploit.
    """

    modes = np.array([-6.0, -1.4, 4.2])
    mode_stds = np.array([0.85, 1.05, 0.9])
    theta_means = np.array([0.22, -0.08, 0.28])
    weights = np.array([0.30, 0.45, 0.25])
    comps = rng.choice(len(modes), size=n, p=weights)

    s = rng.normal(modes[comps], mode_stds[comps])
    s = np.clip(s, cfg.y_min + 0.5, cfg.y_max - 0.5)

    theta = rng.normal(theta_means[comps], 0.22)
    theta = np.clip(theta, -cfg.theta_clip, cfg.theta_clip)

    # A simple proxy for localization drift: longer slanted paths through the
    # area and high-|s| corridors accumulate larger mapping uncertainty.
    normalized_path_length = 1.0 / np.maximum(np.cos(theta), 0.35)
    edge_factor = 0.25 * np.abs(s) / cfg.y_max
    drift_proxy = normalized_path_length + edge_factor + rng.gamma(1.5, 0.08, size=n)

    return Trajectories(s=s, theta=theta, drift_proxy=drift_proxy)


def covariance_from_drift(
    drift_proxy: np.ndarray,
    alpha: float,
    beta: float,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    sigma_s = cfg.sigma_s0 + alpha * drift_proxy
    sigma_theta = cfg.sigma_theta0 + beta * drift_proxy
    return sigma_s, sigma_theta


def add_observation_noise(
    true_traj: Trajectories,
    rng: np.random.Generator,
    cfg: Config,
    alpha: float,
    beta: float,
) -> Tuple[Trajectories, np.ndarray]:
    """Perturb latent representation points and return diagonal covariances."""

    sigma_s, sigma_theta = covariance_from_drift(true_traj.drift_proxy, alpha, beta, cfg)
    obs_s = true_traj.s + rng.normal(0.0, sigma_s)
    obs_theta = true_traj.theta + rng.normal(0.0, sigma_theta)
    obs_s = np.clip(obs_s, cfg.y_min - 1.5, cfg.y_max + 1.5)
    obs_theta = np.clip(obs_theta, -cfg.theta_clip, cfg.theta_clip)
    covariances = np.stack([sigma_s**2, sigma_theta**2], axis=1)
    return Trajectories(obs_s, obs_theta, true_traj.drift_proxy), covariances


def line_from_representation(l_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return point and unit direction for lines induced by l=[s, theta]."""

    s = np.asarray(l_values[..., 0])
    theta = np.asarray(l_values[..., 1])
    points = np.stack([np.zeros_like(s), s], axis=-1)
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    return points, directions


def detection_probability(
    l_values: np.ndarray,
    sensor_y: np.ndarray | float,
    cfg: Config,
) -> np.ndarray:
    """Probability that a sensor at (0, sensor_y) detects a line.

    Detection decays with the minimum geometric distance from the sensor to the
    line and includes a mild heading factor so this is not only 1D crossing
    coverage.
    """

    l_values = np.asarray(l_values)
    sensor_y = np.asarray(sensor_y)
    s = l_values[..., 0][..., None]
    theta = l_values[..., 1][..., None]
    sensor_y = sensor_y.reshape((1,) * (s.ndim - 1) + sensor_y.shape)

    # Line passes through (0, s) with direction (cos theta, sin theta).
    # For sensors on x=0, distance is |(sensor_y - s) * cos(theta)|.
    dist = np.abs((sensor_y - s) * np.cos(theta))
    heading_gain = 0.82 + 0.18 * np.cos(theta) ** 2
    prob = cfg.p_max * heading_gain * np.exp(-(dist**2) / (2.0 * cfg.sensor_range**2))
    return np.clip(prob, 0.0, 0.98)


def set_failure_probability(
    l_values: np.ndarray,
    selected_sensor_y: Iterable[float],
    cfg: Config,
) -> np.ndarray:
    sensors = np.asarray(list(selected_sensor_y), dtype=float)
    if sensors.size == 0:
        return np.ones(l_values.shape[:-1], dtype=float)
    probs = detection_probability(l_values, sensors, cfg)
    return np.prod(1.0 - probs, axis=-1)


def greedy_place_sensors_mean(
    observed: Trajectories,
    candidate_y: np.ndarray,
    cfg: Config,
) -> List[float]:
    selected: List[float] = []
    remaining = list(candidate_y)
    l_values = observed.values
    for _ in range(cfg.k_sensors):
        best_sensor = None
        best_obj = np.inf
        for sensor in remaining:
            obj = np.mean(set_failure_probability(l_values, selected + [sensor], cfg))
            if obj < best_obj:
                best_obj = obj
                best_sensor = float(sensor)
        selected.append(best_sensor)
        remaining.remove(best_sensor)
    return selected


def sample_uncertain_representations(
    observed: Trajectories,
    covariances: np.ndarray,
    rng: np.random.Generator,
    n_samples: int,
    cfg: Config,
) -> np.ndarray:
    eps_s = rng.normal(0.0, np.sqrt(covariances[:, 0])[:, None], size=(len(observed.s), n_samples))
    eps_theta = rng.normal(
        0.0,
        np.sqrt(covariances[:, 1])[:, None],
        size=(len(observed.theta), n_samples),
    )
    samples = np.empty((len(observed.s), n_samples, 2), dtype=float)
    samples[..., 0] = np.clip(observed.s[:, None] + eps_s, cfg.y_min - 2.0, cfg.y_max + 2.0)
    samples[..., 1] = np.clip(
        observed.theta[:, None] + eps_theta,
        -cfg.theta_clip,
        cfg.theta_clip,
    )
    return samples


def greedy_place_sensors_risk_aware(
    observed: Trajectories,
    covariances: np.ndarray,
    candidate_y: np.ndarray,
    rng: np.random.Generator,
    cfg: Config,
) -> List[float]:
    selected: List[float] = []
    remaining = list(candidate_y)
    samples = sample_uncertain_representations(
        observed,
        covariances,
        rng,
        cfg.n_risk_samples,
        cfg,
    )
    flat_samples = samples.reshape(-1, 2)
    for _ in range(cfg.k_sensors):
        best_sensor = None
        best_obj = np.inf
        for sensor in remaining:
            failures = set_failure_probability(flat_samples, selected + [sensor], cfg)
            obj = float(np.mean(failures))
            if obj < best_obj:
                best_obj = obj
                best_sensor = float(sensor)
        selected.append(best_sensor)
        remaining.remove(best_sensor)
    return selected


def uniform_sensor_baseline(candidate_y: np.ndarray, cfg: Config) -> List[float]:
    target_positions = np.linspace(cfg.y_min + 2.0, cfg.y_max - 2.0, cfg.k_sensors)
    selected = []
    available = list(candidate_y)
    for target in target_positions:
        idx = int(np.argmin(np.abs(np.asarray(available) - target)))
        selected.append(float(available.pop(idx)))
    return selected


def perturb_for_evaluation(
    true_traj: Trajectories,
    rng: np.random.Generator,
    cfg: Config,
    alpha: float,
    beta: float,
    n_samples: int,
) -> np.ndarray:
    sigma_s, sigma_theta = covariance_from_drift(true_traj.drift_proxy, alpha, beta, cfg)
    eps_s = rng.normal(0.0, sigma_s[:, None], size=(len(true_traj.s), n_samples))
    eps_theta = rng.normal(0.0, sigma_theta[:, None], size=(len(true_traj.theta), n_samples))
    samples = np.empty((len(true_traj.s), n_samples, 2), dtype=float)
    samples[..., 0] = np.clip(true_traj.s[:, None] + eps_s, cfg.y_min - 2.0, cfg.y_max + 2.0)
    samples[..., 1] = np.clip(true_traj.theta[:, None] + eps_theta, -cfg.theta_clip, cfg.theta_clip)
    return samples


def evaluate_methods(
    methods: Dict[str, List[float]],
    test_true: Trajectories,
    rng: np.random.Generator,
    cfg: Config,
    alpha: float,
    beta: float,
    regime: str,
) -> List[Dict[str, float | str]]:
    samples = perturb_for_evaluation(test_true, rng, cfg, alpha, beta, cfg.n_eval_samples)
    flat = samples.reshape(-1, 2)
    high_uncertainty_mask = test_true.drift_proxy >= np.quantile(test_true.drift_proxy, 0.75)
    high_mask_flat = np.repeat(high_uncertainty_mask, cfg.n_eval_samples)
    rows = []
    for method, sensors in methods.items():
        failure = set_failure_probability(flat, sensors, cfg)
        detection = 1.0 - failure
        rows.append(
            {
                "regime": regime,
                "eval_alpha": alpha,
                "eval_beta": beta,
                "method": method,
                "mean_detection": float(np.mean(detection)),
                "mean_failure": float(np.mean(failure)),
                "expected_undetected_per_100": float(100.0 * np.mean(failure)),
                "worst_quartile_detection": float(np.mean(detection[high_mask_flat])),
            }
        )
    return rows


def plot_geometry(
    true_train: Trajectories,
    observed_train: Trajectories,
    methods: Dict[str, List[float]],
    cfg: Config,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    x_vals = np.array([cfg.y_min, cfg.y_max])
    idx = np.linspace(0, len(true_train.s) - 1, min(90, len(true_train.s))).astype(int)

    # Plot true and observed line segments in the rectangular region.
    for i in idx:
        for traj, color, alpha, lw in [
            (true_train, "0.65", 0.35, 0.7),
            (observed_train, "#d95f02", 0.18, 0.6),
        ]:
            s = traj.s[i]
            theta = traj.theta[i]
            y_vals = s + x_vals * np.tan(theta)
            ax.plot(x_vals, y_vals, color=color, alpha=alpha, linewidth=lw)

    colors = {
        "uniform": "#7570b3",
        "mean_greedy": "#1b9e77",
        "risk_aware": "#e7298a",
    }
    offsets = {"uniform": -0.35, "mean_greedy": 0.0, "risk_aware": 0.35}
    for method, sensors in methods.items():
        ax.scatter(
            np.zeros(len(sensors)) + offsets.get(method, 0.0),
            sensors,
            s=70,
            label=f"{method} sensors",
            marker="o",
            edgecolor="black",
            linewidth=0.6,
            color=colors.get(method, "black"),
            zorder=5,
        )
    ax.axvline(0.0, color="black", linewidth=1.1, linestyle="--", label="barrier x=0")
    ax.set_xlim(cfg.y_min, cfg.y_max)
    ax.set_ylim(cfg.y_min, cfg.y_max)
    ax.set_xlabel("x position")
    ax.set_ylabel("y position / crossing coordinate")
    ax.set_title("Toy barrier geometry with selected sensor locations")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_performance(rows: List[Dict[str, float | str]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    methods = ["uniform", "mean_greedy", "risk_aware"]
    colors = {"uniform": "#7570b3", "mean_greedy": "#1b9e77", "risk_aware": "#e7298a"}
    for regime, linestyle in [("matched_sweep", "-"), ("mismatched_anisotropy", "--")]:
        for method in methods:
            subset = [r for r in rows if r["regime"] == regime and r["method"] == method]
            subset = sorted(subset, key=lambda r: float(r["eval_alpha"]))
            ax.plot(
                [float(r["eval_alpha"]) for r in subset],
                [float(r["mean_detection"]) for r in subset],
                marker="o",
                linewidth=1.8,
                linestyle=linestyle,
                color=colors[method],
                label=f"{method} ({regime})",
            )
    ax.set_xlabel("evaluation drift scale alpha")
    ax.set_ylabel("mean detection probability")
    ax.set_title("Detection performance under matched and mismatched drift")
    values = [float(r["mean_detection"]) for r in rows]
    lower = max(0.0, min(values) - 0.04)
    upper = min(1.0, max(values) + 0.03)
    ax.set_ylim(lower, upper)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_risk_delta(rows: List[Dict[str, float | str]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    colors = {"matched_sweep": "#1b9e77", "mismatched_anisotropy": "#d95f02"}
    for regime in ["matched_sweep", "mismatched_anisotropy"]:
        subset = sorted(
            [r for r in rows if r["regime"] == regime],
            key=lambda r: (float(r["eval_alpha"]), str(r["method"])),
        )
        by_alpha: Dict[float, Dict[str, float]] = {}
        for row in subset:
            by_alpha.setdefault(float(row["eval_alpha"]), {})[str(row["method"])] = float(
                row["mean_detection"]
            )
        xs = sorted(by_alpha)
        deltas = [by_alpha[x]["risk_aware"] - by_alpha[x]["mean_greedy"] for x in xs]
        ax.plot(
            xs,
            deltas,
            marker="o",
            linewidth=1.8,
            color=colors[regime],
            label=regime,
        )
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("evaluation drift scale alpha")
    ax.set_ylabel("risk-aware minus mean-greedy detection")
    ax.set_title("Risk-aware margin over mean-greedy placement")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_uncertainty(
    observed_train: Trajectories,
    covariances: np.ndarray,
    cfg: Config,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    sample = np.linspace(0, len(observed_train.s) - 1, min(80, len(observed_train.s))).astype(int)
    ax.scatter(observed_train.s, observed_train.theta, s=9, color="0.35", alpha=0.35)
    t = np.linspace(0, 2 * np.pi, 80)
    for i in sample[::3]:
        sig_s = np.sqrt(covariances[i, 0])
        sig_t = np.sqrt(covariances[i, 1])
        ax.plot(
            observed_train.s[i] + 1.5 * sig_s * np.cos(t),
            observed_train.theta[i] + 1.5 * sig_t * np.sin(t),
            color="#d95f02",
            alpha=0.22,
            linewidth=0.7,
        )
    ax.set_xlabel("observed crossing coordinate s")
    ax.set_ylabel("observed heading theta")
    ax.set_title("Representation-space observations with drift-linked uncertainty")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_rows_csv(rows: List[Dict[str, float | str]], path: Path) -> None:
    fieldnames = [
        "regime",
        "eval_alpha",
        "eval_beta",
        "method",
        "mean_detection",
        "mean_failure",
        "expected_undetected_per_100",
        "worst_quartile_detection",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()

    cfg = Config(seed=args.seed, output_dir=args.output_dir)
    out_dir = Path(cfg.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    true_train = generate_trajectories(cfg.n_train, rng, cfg)
    observed_train, train_cov = add_observation_noise(
        true_train,
        rng,
        cfg,
        alpha=cfg.alpha_train,
        beta=cfg.beta_train,
    )
    test_true = generate_trajectories(cfg.n_test, rng, cfg)
    candidate_y = np.linspace(cfg.y_min, cfg.y_max, cfg.n_candidates)

    # The risk-aware optimizer receives only training observations and their
    # training covariance model, never held-out true trajectories.
    methods = {
        "uniform": uniform_sensor_baseline(candidate_y, cfg),
        "mean_greedy": greedy_place_sensors_mean(observed_train, candidate_y, cfg),
        "risk_aware": greedy_place_sensors_risk_aware(
            observed_train,
            train_cov,
            candidate_y,
            rng,
            cfg,
        ),
    }

    eval_rows: List[Dict[str, float | str]] = []
    drift_values = [0.0, 0.15, 0.30, cfg.alpha_train, 0.65, 0.90]
    for alpha in drift_values:
        eval_rows.extend(
            evaluate_methods(
                methods,
                test_true,
                rng,
                cfg,
                alpha=alpha,
                beta=cfg.beta_train,
                regime="matched_sweep",
            )
        )
        eval_rows.extend(
            evaluate_methods(
                methods,
                test_true,
                rng,
                cfg,
                alpha=alpha,
                beta=cfg.beta_train * 2.0,
                regime="mismatched_anisotropy",
            )
        )

    write_rows_csv(eval_rows, out_dir / "results_table.csv")
    plot_geometry(true_train, observed_train, methods, cfg, fig_dir / "geometry_selected_sensors.png")
    plot_performance(eval_rows, fig_dir / "performance_vs_drift.png")
    plot_risk_delta(eval_rows, fig_dir / "risk_margin_vs_drift.png")
    plot_uncertainty(observed_train, train_cov, cfg, fig_dir / "representation_uncertainty.png")

    summary = {
        "config": asdict(cfg),
        "sensor_locations": methods,
        "figure_paths": {
            "geometry": str(fig_dir / "geometry_selected_sensors.png"),
            "performance": str(fig_dir / "performance_vs_drift.png"),
            "risk_margin": str(fig_dir / "risk_margin_vs_drift.png"),
            "uncertainty": str(fig_dir / "representation_uncertainty.png"),
        },
        "results_csv": str(out_dir / "results_table.csv"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print("Sensor locations:")
    for method, sensors in methods.items():
        print(f"  {method:12s}: " + ", ".join(f"{s:+.2f}" for s in sensors))
    print("\nResults table:")
    print("regime,alpha,method,mean_detection,mean_failure,undetected_per_100,worst_quartile_detection")
    for row in eval_rows:
        print(
            f"{row['regime']},{row['eval_alpha']:.2f},{row['method']},"
            f"{row['mean_detection']:.4f},{row['mean_failure']:.4f},"
            f"{row['expected_undetected_per_100']:.2f},"
            f"{row['worst_quartile_detection']:.4f}"
        )
    print(f"\nWrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
