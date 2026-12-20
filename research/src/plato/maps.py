"""The map: one rotation + one global scale, fit in closed form (orthogonal Procrustes).

    z_B_hat = mu_B + s * R (z_A - mu_A)
    R = U V^T   where   Z~_B Z~_A^T = U S V^T
    s = ||Z~_B||_F / ||Z~_A||_F          (match the recipient's overall spread)

Z~ are centered key matrices, one key per column. "Rotation" allows reflections and
semi-orthogonal maps between different hidden widths.
"""
from __future__ import annotations

import torch


def center(Z: torch.Tensor):
    mu = Z.mean(0)
    return mu, Z - mu


def fit_rotation(ZA: torch.Tensor, ZB: torch.Tensor,
                 ZA_val: torch.Tensor | None = None, ZB_val: torch.Tensor | None = None) -> dict:
    """ZA [n, dA] donor keys, ZB [n, dB] recipient keys (same facts, same order).

    The scale needs care when dA > dB: R = U V^T then has orthonormal *rows*, so it projects
    out dA-dB dimensions and ||R z|| < ||z||. Setting s = ||Z~_B||/||Z~_A|| therefore
    systematically under-scales the injected vector. If validation keys are supplied we
    calibrate against the *projected* norm instead.
    """
    muA, Ac = center(ZA)
    muB, Bc = center(ZB)
    U, S, Vh = torch.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vh
    if ZA_val is not None and ZB_val is not None:
        proj = (ZA_val - muA) @ R.T
        s = (ZB_val - muB).norm() / proj.norm()
        scale_mode = "val_projected"
    else:
        s = Bc.norm() / Ac.norm()
        scale_mode = "frobenius"
    return {"muA": muA, "muB": muB, "R": R, "s": s, "sv": S, "scale_mode": scale_mode,
            "retained_energy": (S.pow(2).sum() / (Ac.pow(2).sum() * Bc.pow(2).sum()).sqrt()).item()}


def apply_map(m: dict, X: torch.Tensor) -> torch.Tensor:
    return m["muB"] + m["s"] * (X - m["muA"]) @ m["R"].T


def random_rotation(m: dict, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    U, _, Vh = torch.linalg.svd(torch.randn(m["R"].shape, generator=g), full_matrices=False)
    return {**m, "R": U @ Vh}


def shuffled_rotation(m: dict, ZA: torch.Tensor, ZB: torch.Tensor, seed: int = 0) -> dict:
    """Fit on broken fact-correspondence: keeps marginals, destroys the pairing."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ZB), generator=g)
    return fit_rotation(ZA, ZB[perm])


def ridge_map(ZA: torch.Tensor, ZB: torch.Tensor, lam: float | None = None) -> dict:
    """Linear map fit by ridge regression, for the "more flexible maps" comparison."""
    muA, Ac = center(ZA)
    muB, Bc = center(ZB)
    if lam is None:
        lam = 1e-2 * Ac.shape[0]
    dA = Ac.shape[1]
    W = torch.linalg.solve(Ac.T @ Ac + lam * torch.eye(dA, dtype=Ac.dtype), Ac.T @ Bc)
    # rescale so the mapped keys match the recipient's overall spread (paper: "ridge, rescaled")
    pred = Ac @ W
    s = Bc.norm() / pred.norm()
    return {"muA": muA, "muB": muB, "W": W, "s": s, "kind": "ridge"}


def apply_ridge(m: dict, X: torch.Tensor) -> torch.Tensor:
    return m["muB"] + m["s"] * (X - m["muA"]) @ m["W"]


def pca_basis(Z: torch.Tensor, k: int):
    """Top-k principal directions of centered Z (rows = samples)."""
    _, Zc = center(Z)
    U, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
    return Vh[:k].T, S[:k], Zc.mean(0)


def fit_rotation_pca(ZA: torch.Tensor, ZB: torch.Tensor, k: int) -> dict:
    """Fit the map in each model's top-k principal subspace; off-subspace handled by caller."""
    VA, _, _ = pca_basis(ZA, k)
    VB, _, _ = pca_basis(ZB, k)
    YA, YB = ZA @ VA, ZB @ VB          # [n, k] coordinates
    muA, Ac = center(YA)
    muB, Bc = center(YB)
    U, _, Vh = torch.linalg.svd(Bc.T @ Ac, full_matrices=False)
    return {"VA": VA, "VB": VB, "muA": muA, "muB": muB, "R": U @ Vh,
            "s": Bc.norm() / Ac.norm(), "k": k, "ZB_mean": ZB.mean(0)}


def apply_map_pca(m: dict, X: torch.Tensor) -> torch.Tensor:
    """Map into recipient space; recipient coords outside the top-k subspace get the train mean."""
    y = (X @ m["VA"] - m["muA"]) @ m["R"].T
    out = m["ZB_mean"].expand(len(X), -1).clone()
    out[:, :] = m["ZB_mean"] + (y * m["s"]) @ m["VB"].T
    return out
