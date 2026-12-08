from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    a: [N, 3], b: [M, 3]
    returns: [N, M] squared Euclidean distances
    """
    aa = np.sum(a * a, axis=1, keepdims=True)          # [N, 1]
    bb = np.sum(b * b, axis=1, keepdims=True).T        # [1, M]
    ab = a @ b.T                                       # [N, M]
    return np.maximum(aa + bb - 2.0 * ab, 0.0)


def _min_pairwise_dist(points: np.ndarray) -> float:
    if len(points) < 2:
        return float("inf")
    d2 = _pairwise_sq_dists(points, points)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(d2.min()))


def _make_candidate_pool(
    levels: int = 9,
    avoid_gray: bool = True,
    gray_margin: float = 0.25,
    include_corners: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """
    Build candidate RGB colors in [-1, 1]^3.

    levels:
        Number of grid values per channel.
        Example: 9 -> {-1.0, -0.75, ..., 1.0}
    avoid_gray:
        If True, remove colors close to the gray diagonal.
    gray_margin:
        Larger = more strongly avoid low-chroma / near-gray colors.
        A point is considered too gray if max(rgb) - min(rgb) < gray_margin.
    include_corners:
        Ensures cube corners are present (good for early high-separation picks).
    """
    vals = np.linspace(-1.0, 1.0, levels, dtype=dtype)
    rr, gg, bb = np.meshgrid(vals, vals, vals, indexing="ij")
    cand = np.stack([rr.reshape(-1), gg.reshape(-1), bb.reshape(-1)], axis=1)

    if avoid_gray:
        chroma = cand.max(axis=1) - cand.min(axis=1)
        cand = cand[chroma >= gray_margin]

    if include_corners:
        corners = np.array(
            [
                [-1, -1, -1],
                [-1, -1,  1],
                [-1,  1, -1],
                [-1,  1,  1],
                [ 1, -1, -1],
                [ 1, -1,  1],
                [ 1,  1, -1],
                [ 1,  1,  1],
            ],
            dtype=dtype,
        )
        cand = np.concatenate([cand, corners], axis=0)

    # unique rows
    cand = np.unique(cand, axis=0)
    return cand


def make_maximally_spaced_rgb_codebook(
    n_classes: int,
    *,
    fixed_colors: Optional[Dict[int, Tuple[float, float, float]]] = None,
    levels: Optional[int] = None,
    avoid_gray: bool = True,
    gray_margin: float = 0.25,
    seed: int = 1337,
    first_strategy: str = "corners",
) -> Dict[int, Tuple[float, float, float]]:
    """
    Build a codebook of RGB anchors in [-1, 1]^3 for n_classes.

    Strategy:
      - candidate pool on a grid
      - greedy farthest-point sampling (max-min distance)
      - optional fixed colors for selected classes

    Args:
        n_classes:
            Number of classes in the dataset.
        fixed_colors:
            Optional mapping like {0: (-1, -1, -1)} to reserve specific classes.
        levels:
            Candidate grid resolution per axis.
            If None, chosen automatically from n_classes.
        avoid_gray:
            Avoid colors near the gray diagonal.
        gray_margin:
            Threshold for low-chroma filtering.
        seed:
            Random seed for deterministic tie-breaking.
        first_strategy:
            "corners": seed with the most saturated corner-like candidates
            "random": random initial pick among candidates
            "center_avoid": pick candidate farthest from (0,0,0)

    Returns:
        dict[class_id] = (r, g, b) in [-1, 1]
    """
    assert n_classes >= 1
    fixed_colors = fixed_colors or {}

    # Auto grid size:
    # for ~150 classes, levels=11 gives 1331 raw candidates before filtering
    if levels is None:
        levels = max(7, int(math.ceil((n_classes * 6) ** (1 / 3))))
        # round to odd so 0 is included
        if levels % 2 == 0:
            levels += 1

    rng = np.random.default_rng(seed)
    cand = _make_candidate_pool(
        levels=levels,
        avoid_gray=avoid_gray,
        gray_margin=gray_margin,
    )

    # remove fixed colors from candidate pool if duplicated
    if fixed_colors:
        fixed_arr = np.array(list(fixed_colors.values()), dtype=np.float32)
        d2 = _pairwise_sq_dists(cand, fixed_arr)
        keep = (d2.min(axis=1) > 1e-12)
        cand = cand[keep]

    selected = []
    selected_ids = []

    # Add fixed colors first (ordered by class id for determinism)
    for cls_id in sorted(fixed_colors.keys()):
        selected.append(np.array(fixed_colors[cls_id], dtype=np.float32))
        selected_ids.append(cls_id)

    remaining = n_classes - len(selected)
    if remaining < 0:
        raise ValueError("More fixed_colors provided than n_classes.")

    if remaining == 0:
        # just return fixed
        return {k: tuple(map(float, v)) for k, v in fixed_colors.items()}

    if len(cand) < remaining:
        raise ValueError(
            f"Not enough candidate colors ({len(cand)}) for {remaining} free classes. "
            f"Increase levels or reduce gray_margin."
        )

    # Pick initial point if nothing is fixed
    if len(selected) == 0:
        if first_strategy == "corners":
            # prefer high-chroma / high-norm points
            score = np.linalg.norm(cand, axis=1) + 0.25 * (cand.max(axis=1) - cand.min(axis=1))
            first_idx = int(np.argmax(score))
        elif first_strategy == "center_avoid":
            score = np.linalg.norm(cand, axis=1)
            first_idx = int(np.argmax(score))
        elif first_strategy == "random":
            first_idx = int(rng.integers(len(cand)))
        else:
            raise ValueError(f"Unknown first_strategy={first_strategy}")

        selected.append(cand[first_idx])
        cand = np.delete(cand, first_idx, axis=0)

    # Greedy farthest-point sampling
    selected_arr = np.stack(selected, axis=0)  # [S, 3]
    while len(selected) < n_classes:
        d2 = _pairwise_sq_dists(cand, selected_arr)   # [Ncand, S]
        min_d2 = d2.min(axis=1)                       # distance to nearest selected color

        # tie-breaker: slightly prefer saturated / non-gray colors
        chroma = cand.max(axis=1) - cand.min(axis=1)
        score = min_d2 + 1e-3 * chroma

        # highest of the min distances
        best = np.flatnonzero(score == score.max())
        idx = int(rng.choice(best))  # deterministic under seed

        chosen = cand[idx]
        selected.append(chosen)
        selected_arr = np.vstack([selected_arr, chosen[None]])
        cand = np.delete(cand, idx, axis=0)

    # Assign free colors to unfixed class ids in numeric order
    codebook = dict(fixed_colors)
    free_class_ids = [i for i in range(n_classes) if i not in codebook]

    # selected contains fixed colors first, then sampled colors
    used_fixed = len(fixed_colors)
    free_colors = selected[used_fixed:]

    for cls_id, color in zip(free_class_ids, free_colors):
        codebook[cls_id] = tuple(map(float, color))

    return codebook


def codebook_to_lut(codebook: Dict[int, Tuple[float, float, float]]) -> torch.Tensor:
    """
    Convert dict[int] -> RGB tuple into a [K, 3] torch LUT.
    Assumes class ids are 0..K-1.
    """
    n_classes = max(codebook.keys()) + 1
    lut = torch.zeros((n_classes, 3), dtype=torch.float32)
    for cls_id, rgb in codebook.items():
        lut[cls_id] = torch.tensor(rgb, dtype=torch.float32)
    return lut


def summarize_codebook(codebook: Dict[int, Tuple[float, float, float]]) -> dict:
    pts = np.array([codebook[i] for i in sorted(codebook.keys())], dtype=np.float32)
    min_dist = _min_pairwise_dist(pts)
    chroma = pts.max(axis=1) - pts.min(axis=1)
    return {
        "n_classes": len(codebook),
        "min_pairwise_dist": float(min_dist),
        "mean_chroma": float(chroma.mean()),
        "min_chroma": float(chroma.min()),
        "max_chroma": float(chroma.max()),
    }

if __name__ == "__main__":
    n_classes = 7
    cls2rgb = make_maximally_spaced_rgb_codebook(
        n_classes=n_classes,
        fixed_colors={0: (-1.0, -1.0, -1.0)},  # optional
        levels=9,
        avoid_gray=True,
        gray_margin=0.25,
        seed=1337,
    )
    print(cls2rgb)

    summary = summarize_codebook(cls2rgb)
    print(summary)