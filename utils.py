import numpy as np

def manifold_adherence_norm(A: np.ndarray, a: np.ndarray, *, relative: bool = False, eps: float = 1e-12):
    """
    Compute projection residual norm of action 'a' onto column space of A:
        ||a - P_A(a)||_2 = min_c ||a - A c||_2

    Args:
        A: [action_dim, k] matrix, columns are k neighbor expert actions
        a: [action_dim] or [action_dim, 1] rollout predicted action
        relative: if True, return ||res|| / (||a|| + eps)
        eps: small number to avoid divide-by-zero

    Returns:
        residual_norm (float)
        projection (np.ndarray) shape [action_dim]
        coeffs (np.ndarray) shape [k]
    """
    if A.ndim != 2:
        raise ValueError(f"A must be 2D [action_dim, k], got shape {A.shape}")
    d, k = A.shape

    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 1 or a.shape[0] != d:
        raise ValueError(f"a must be [action_dim] (or [action_dim,1]) with action_dim={d}, got shape {a.shape}")

    # Solve least squares: min_c ||A c - a||_2
    coeffs, *_ = np.linalg.lstsq(A, a, rcond=None)  # coeffs: [k]
    projection = A @ coeffs                          # [d]
    residual = a - projection                        # [d]
    res_norm = float(np.linalg.norm(residual, ord=2))

    if relative:
        res_norm = res_norm / (float(np.linalg.norm(a, ord=2)) + eps)

    return res_norm, projection, coeffs

def manifold_adherence_norm_svd(
    A: np.ndarray,
    a: np.ndarray,
    *,
    relative: bool = False,
    svd_tol: float = 1e-3,
    eps: float = 1e-12,
):
    """
    Projection residual using truncated SVD.

    Keeps only singular values sigma_i such that
        sigma_i / sigma_max >= svd_tol
    """
    d, k = A.shape

    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]

    # SVD
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    sigma_max = S[0]

    # Keep only significant directions
    keep = S / (sigma_max + eps) >= svd_tol
    if not np.any(keep):
        # Degenerate case: no reliable manifold
        residual = a
        res_norm = np.linalg.norm(residual)
        if relative:
            res_norm /= (np.linalg.norm(a) + eps)
        return res_norm, np.zeros_like(a), np.zeros(k)

    U_r = U[:, keep]
    S_r = S[keep]
    Vt_r = Vt[keep, :]

    # Projection: P = U_r U_r^T
    projection = U_r @ (U_r.T @ a)
    residual = a - projection
    res_norm = float(np.linalg.norm(residual))

    if relative:
        res_norm /= (float(np.linalg.norm(a)) + eps)

    return res_norm, projection, None


def manifold_adherence_normalized(
    A: np.ndarray,
    a: np.ndarray,
    *,
    method: str = "svd",      # "svd" or "lstsq"
    svd_tol: float = 1e-3,    # keep singular values sigma/sigma_max >= tol
    eps: float = 1e-12,
):
    """
    Normalized manifold adherence metrics for action a w.r.t. span(A).

    Returns a dict with:
      - abs_residual: ||a - P(a)||_2
      - rel_residual: ||a - P(a)||_2 / (||a||_2 + eps)
      - rel_energy:   ||a - P(a)||_2^2 / (||a||_2^2 + eps)
      - dimnorm_rel_energy: rel_energy / ((d-r)/d + eps)   (≈1 for random a)
      - r_eff: effective rank used (r)
      - projection: projected vector P(a)
    """
    # print("computing manifold adherence normalized")
    if A.ndim != 2:
        raise ValueError(f"A must be 2D [d,k], got {A.shape}")
    d, k = A.shape

    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 1 or a.shape[0] != d:
        raise ValueError(f"a must be [d] (or [d,1]) with d={d}, got {a.shape}")

    a_norm = float(np.linalg.norm(a, ord=2))
    a_energy = a_norm * a_norm

    if method == "lstsq":
        # r_eff is numerical rank reported by lstsq? numpy doesn't return it directly here,
        # so we approximate via SVD for r_eff only (cheap at small d,k).
        coeffs, *_ = np.linalg.lstsq(A, a, rcond=None)
        projection = A @ coeffs
        # estimate effective rank
        S = np.linalg.svd(A, compute_uv=False)
        r_eff = int(np.sum(S / (S[0] + eps) >= svd_tol))

    elif method == "svd":
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        if S.size == 0:
            r_eff = 0
            projection = np.zeros_like(a)
        else:
            keep = (S / (S[0] + eps)) >= svd_tol
            r_eff = int(np.sum(keep))
            if r_eff == 0:
                projection = np.zeros_like(a)
            else:
                U_r = U[:, keep]                 # [d, r]
                projection = U_r @ (U_r.T @ a)    # P(a) = U_r U_r^T a
    else:
        raise ValueError("method must be 'svd' or 'lstsq'")

    residual = a - projection
    abs_residual = float(np.linalg.norm(residual, ord=2))
    rel_residual = abs_residual / (a_norm + eps)
    rel_energy = (abs_residual * abs_residual) / (a_energy + eps)

    # Dimension-normalized energy (≈1 for isotropic random a)
    # Use r_eff capped in [0,d]
    r_eff = max(0, min(d, r_eff))
    baseline = (d - r_eff) / d  # expected rel_energy for random a
    dimnorm_rel_energy = rel_energy / (baseline + eps)

    return {
        "abs_residual": abs_residual,
        "rel_residual": rel_residual,
        "rel_energy": rel_energy,
        "dimnorm_rel_energy": dimnorm_rel_energy,
        "r_eff": r_eff,
        "projection": projection,
    }


# -------------------- quick demo --------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d = 7
    k = 3
    A = rng.standard_normal((d, k))
    a = rng.standard_normal(d)

    out = manifold_adherence_normalized(A, a, method="svd", svd_tol=1e-3)
    print("r_eff:", out["r_eff"])
    print("abs_residual:", out["abs_residual"])
    print("rel_residual:", out["rel_residual"])
    print("rel_energy:", out["rel_energy"])
    print("dimnorm_rel_energy:", out["dimnorm_rel_energy"])

# -------------------- Minimal demo --------------------
if __name__ == "__main__":
    # action_dim = 7
    # k = 10

    # rng = np.random.default_rng(0)

    # # Neighbor expert actions: columns of A
    # A = rng.standard_normal((action_dim, k))

    # # Rollout predicted action
    # a = rng.standard_normal(action_dim)

    # err_abs, proj, c = manifold_adherence_norm(A, a, relative=False)
    # err_rel, _, _ = manifold_adherence_norm(A, a, relative=True)

    # print("A shape:", A.shape)
    # print("a shape:", a.shape)
    # print("abs projection error ||a - P_A(a)||:", err_abs)
    # print("rel projection error ||a - P_A(a)|| / ||a||:", err_rel)

    action_dim = 7
    k = 7

    rng = np.random.default_rng(0)

    # Neighbor expert actions: columns of A
    A = rng.standard_normal((action_dim, k))
    a = rng.standard_normal(action_dim)

    for i in range(1,k):
        _A = A[:, :i]
        # Rollout predicted action

        # err_abs, proj, c = manifold_adherence_norm_svd(_A, a, relative=False)
        # err_rel, _, _ = manifold_adherence_norm_svd(_A, a, relative=True)

        # err_abs,err_rel, rel_energy = manifold_adherence_normalized(_A, a, method="svd")
        # # err_abs,err_rel, proj, c = manifold_adherence_normalized(_A, a, method="lstsq")
        # print("A shape:", _A.shape)
        # # print("a shape:", a.shape)
        # print("abs projection error ||a - P_A(a)||:", err_abs)
        # print("rel projection error ||a - P_A(a)|| / ||a||:", err_rel)

        out = manifold_adherence_normalized(A, a, method="svd", svd_tol=1e-3)
        print(f"____________{i} neighbors____________")
        print("r_eff:", out["r_eff"])
        print("abs_residual:", out["abs_residual"])
        print("rel_residual:", out["rel_residual"])
        print("rel_energy:", out["rel_energy"])
        print("dimnorm_rel_energy:", out["dimnorm_rel_energy"])
