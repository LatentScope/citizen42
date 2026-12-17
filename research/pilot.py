"""NoS offline synthetic study. Python 3.12 and NumPy. No model or network."""

import json
from pathlib import Path

import numpy as np


def score(logits, families, seed=7):
    """Canonical order [pair, A/B, X/Y]. Values are final-position raw logits."""
    a = np.asarray(logits, dtype=float)
    if a.shape != (len(families), 2, 2) or not np.isfinite(a).all():
        raise ValueError("Expected finite paired logits")
    if any(not isinstance(f, str) or not f.strip() for f in families):
        raise ValueError("Missing family")
    margin = a[:, :, 0] - a[:, :, 1]
    d = margin[:, 0] - margin[:, 1]
    labels = sorted(set(families))
    if len(labels) < 2 or not np.isfinite(d).all():
        raise ValueError("Need at least two families and finite contrasts")
    m = np.array([d[np.asarray(families) == f].mean() for f in labels])
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(m, len(m)).mean() for _ in range(5000)])
    return {
        "pairs": len(d),
        "families": len(m),
        "delta_nats": float(m.mean()),
        "mean_absolute_family_delta": float(abs(m).mean()),
        "interval95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "family_means": dict(zip(labels, m.tolist())),
        "pair_delta": d.tolist(),
        "seed": seed,
        "resamples": 5000,
    }


def plate(features, delta):
    """Construct edges before projecting. Colour is supplied separately."""
    a = np.asarray(features, dtype=float)
    if a.ndim != 2 or len(a) < 5 or len(delta) != len(a) or not np.isfinite(a).all():
        raise ValueError("Invalid features")
    a = a - a.mean(0)
    if np.linalg.matrix_rank(a) < 2:
        raise ValueError("Projection needs two dimensions")
    _, s, v = np.linalg.svd(a, full_matrices=False)
    basis = v[:2].copy()
    for row in basis:
        if row[np.argmax(abs(row))] < 0:
            row *= -1
    xy = a @ basis.T
    xy = (xy - (xy.min(0) + xy.max(0)) / 2) * min([1030, 495] / np.ptp(xy, axis=0)) + [
        600,
        407,
    ]
    dist = np.linalg.norm(a[:, None] - a[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    edges = sorted(
        {
            tuple(sorted([i, int(j)]))
            for i, r in enumerate(dist)
            for j in np.argsort(r, kind="stable")[:4]
        }
    )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800">',
        '<rect width="100%" height="100%" fill="#0B1C30"/>',
        '<g font-family="DejaVu Sans" fill="#FAF4E6">',
        '<text x="54" y="52" font-size="18" letter-spacing="3">NORTH OF SEVEN    /    SIMULATED    /    01</text>',
        '<text x="54" y="110" font-size="36">Do nearby patterns share a tendency?</text>',
    ]
    for i, j in edges:
        x, y = xy[i]
        u, w = xy[j]
        lines.append(
            f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {w:.2f}" stroke="#B6D1DA" opacity=".46" fill="none"/>'
        )
    for (x, y), d in zip(xy, delta):
        color = "#EDB677" if d > 0 else "#75DCD1" if d < 0 else "#FFFFFF"
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}" stroke="#0B1C30"/>'
        )
    lines += [
        '<text x="54" y="727" font-size="20"><tspan fill="#EDB677">Positive</tspan>   /   <tspan fill="#75DCD1">Negative</tspan>   /   White = zero     ·     Paired log-odds change</text>',
        f'<text x="54" y="766" font-size="18">PCA retains {100 * sum(s[:2] ** 2) / sum(s**2):.1f}% of variance   ·   Four neighbours in original space   ·   Synthetic data only</text></g></svg>',
    ]
    return "\n".join(lines), {"edges": edges, "xy": xy.tolist()}


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    f = rng.normal(size=(144, 8))
    f[:, :2] *= 3
    # Deliberately plant a relationship; never interpret as model evidence.
    a = rng.normal(0, 0.35, (144, 2, 2))
    a[:, 0, 0] += 0.35 * f[:, 0]
    groups = [f"family-{i // 6:02}" for i in range(len(f))]
    result = score(a, groups)
    svg, geometry = plate(f, result["pair_delta"])
    Path("simulated.svg").write_text(svg, encoding="utf-8")
    Path("simulated.json").write_text(
        json.dumps(
            {
                "status": "SIMULATED",
                "fixture_seed": 42,
                "numpy": np.__version__,
                "labels": groups,
                "features": f.tolist(),
                "logits": a.tolist(),
                "geometry": geometry,
                "result": result,
            },
            indent=2,
            allow_nan=False,
        )
    )
