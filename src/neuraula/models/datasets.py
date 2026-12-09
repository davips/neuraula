"""Built-in synthetic datasets and patterns for MLP, Kohonen SOM, and Hopfield networks."""

from __future__ import annotations

from typing import Any

import numpy as np


def make_mlp_dataset(
    name: str = "xor",
    n_samples: int = 120,
    noise: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 2D binary classification dataset for MLP training and visualization."""
    rng = np.random.default_rng(seed)

    if name == "xor_table":
        X = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
        y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)
        return X, y

    if name == "xor":
        centers = np.array([[-0.8, -0.8], [-0.8, 0.8], [0.8, -0.8], [0.8, 0.8]])
        labels = np.array([0.0, 1.0, 1.0, 0.0])
        per_cluster = max(1, n_samples // 4)
        xs, ys = [], []
        for c, lbl in zip(centers, labels):
            pts = c + rng.normal(0.0, max(0.02, noise * 1.8), size=(per_cluster, 2))
            xs.append(pts)
            ys.append(np.full((per_cluster, 1), lbl))
        X = np.vstack(xs)
        y = np.vstack(ys)
    elif name == "circles":
        half = n_samples // 2
        angles_in = rng.uniform(0, 2 * np.pi, half)
        r_in = rng.normal(0.45, max(0.02, noise), half)
        inner = np.column_stack([r_in * np.cos(angles_in), r_in * np.sin(angles_in)])

        angles_out = rng.uniform(0, 2 * np.pi, n_samples - half)
        r_out = rng.normal(1.05, max(0.02, noise), n_samples - half)
        outer = np.column_stack([r_out * np.cos(angles_out), r_out * np.sin(angles_out)])

        X = np.vstack([inner, outer])
        y = np.vstack([np.ones((half, 1)), np.zeros((n_samples - half, 1))])
    elif name == "moons":
        half = n_samples // 2
        t1 = np.linspace(0, np.pi, half)
        m1 = np.column_stack([np.cos(t1) - 0.5, np.sin(t1) - 0.2])
        t2 = np.linspace(0, np.pi, n_samples - half)
        m2 = np.column_stack([0.5 - np.cos(t2), 0.3 - np.sin(t2)])
        X = np.vstack([m1, m2]) + rng.normal(0.0, max(0.02, noise), size=(n_samples, 2))
        y = np.vstack([np.zeros((half, 1)), np.ones((n_samples - half, 1))])
    elif name == "linear":
        half = n_samples // 2
        c0 = np.array([-0.6, -0.5]) + rng.normal(0.0, 0.25 + noise, size=(half, 2))
        c1 = np.array([0.6, 0.5]) + rng.normal(0.0, 0.25 + noise, size=(n_samples - half, 2))
        X = np.vstack([c0, c1])
        y = np.vstack([np.zeros((half, 1)), np.ones((n_samples - half, 1))])
    elif name == "spiral":
        half = n_samples // 2
        theta = np.linspace(0.2, 2.8 * np.pi, half)
        r = np.linspace(0.15, 1.25, half)
        s0 = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
        s1 = np.column_stack([r * np.cos(theta + np.pi), r * np.sin(theta + np.pi)])
        X = np.vstack([s0, s1]) + rng.normal(0.0, max(0.01, noise * 0.6), size=(2 * half, 2))
        y = np.vstack([np.zeros((half, 1)), np.ones((half, 1))])
    else:
        raise ValueError(f"Unknown MLP dataset: {name!r}")

    perm = rng.permutation(len(X))
    return X[perm].astype(np.float64), y[perm].astype(np.float64)


def make_som_dataset(
    name: str = "rgb_colors",
    n_samples: int = 160,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate an unsupervised dataset for Kohonen Self-Organizing Maps."""
    rng = np.random.default_rng(seed)

    if name == "rgb_colors":
        anchors = np.array(
            [
                [0.95, 0.15, 0.15],  # red
                [0.15, 0.85, 0.25],  # green
                [0.15, 0.35, 0.95],  # blue
                [0.95, 0.85, 0.15],  # yellow
                [0.15, 0.85, 0.90],  # cyan
                [0.85, 0.20, 0.85],  # magenta
                [0.95, 0.52, 0.12],  # orange
                [0.55, 0.25, 0.90],  # purple
            ]
        )
        per = max(1, n_samples // len(anchors))
        pts = [
            np.clip(a + rng.normal(0.0, 0.09, size=(per, 3)), 0.0, 1.0)
            for a in anchors
        ]
        X = np.vstack(pts)
        meta = {"mode": "rgb", "input_dim": 3, "name": name}
    elif name == "blobs_2d":
        centers = np.array([[-0.7, -0.7], [-0.7, 0.7], [0.7, -0.7], [0.7, 0.7]])
        per = max(1, n_samples // 4)
        X = np.vstack([c + rng.normal(0.0, 0.18, size=(per, 2)) for c in centers])
        meta = {"mode": "2d", "input_dim": 2, "name": name}
    elif name == "ring_2d":
        angles = rng.uniform(0, 2 * np.pi, n_samples)
        radii = rng.normal(0.85, 0.10, n_samples)
        X = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        meta = {"mode": "2d", "input_dim": 2, "name": name}
    elif name == "square_2d":
        X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
        meta = {"mode": "2d", "input_dim": 2, "name": name}
    else:
        raise ValueError(f"Unknown SOM dataset: {name!r}")

    perm = rng.permutation(len(X))
    return X[perm].astype(np.float64), meta


def _ascii_to_bipolar(art: str) -> list[int]:
    lines = [line.strip() for line in art.strip().splitlines() if line.strip()]
    return [1 if ch == "#" else -1 for line in lines for ch in line]


HOPFIELD_PATTERNS_5X5: dict[str, list[int]] = {
    "T": _ascii_to_bipolar(
        """
        #####
        ..#..
        ..#..
        ..#..
        ..#..
        """
    ),
    "X": _ascii_to_bipolar(
        """
        #...#
        .#.#.
        ..#..
        .#.#.
        #...#
        """
    ),
    "O": _ascii_to_bipolar(
        """
        .###.
        #...#
        #...#
        #...#
        .###.
        """
    ),
    "H": _ascii_to_bipolar(
        """
        #...#
        #...#
        #####
        #...#
        #...#
        """
    ),
    "+": _ascii_to_bipolar(
        """
        ..#..
        ..#..
        #####
        ..#..
        ..#..
        """
    ),
    "L": _ascii_to_bipolar(
        """
        #....
        #....
        #....
        #....
        #####
        """
    ),
}


def make_hopfield_patterns(
    names: list[str] | None = None,
) -> dict[str, Any]:
    """Return a 5x5 bipolar pattern bank for Hopfield associative memory."""
    selected = names if names else ["T", "X", "O"]
    patterns = []
    valid_names = []
    for n in selected:
        if n in HOPFIELD_PATTERNS_5X5:
            valid_names.append(n)
            patterns.append(HOPFIELD_PATTERNS_5X5[n])
    if not patterns:
        valid_names = ["T", "X", "O"]
        patterns = [HOPFIELD_PATTERNS_5X5[n] for n in valid_names]
    return {
        "rows": 5,
        "cols": 5,
        "names": valid_names,
        "patterns": patterns,
        "catalog": list(HOPFIELD_PATTERNS_5X5.keys()),
    }
