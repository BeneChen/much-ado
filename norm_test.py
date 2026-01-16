import numpy as np

# 你把自己的函数 import 进来：
from utils import manifold_adherence_normalized

# def manifold_adherence_normalized(A, a, method="svd", svd_tol=1e-3, eps=1e-12):
#     # 这里假设你已经有这个函数；为了脚本完整，略去实现
#     raise NotImplementedError

def ortho_complement_basis(U):
    """
    Given U [d,r] orthonormal, return an orthonormal basis for its orthogonal complement [d, d-r]
    """
    d, r = U.shape
    # random matrix then QR with U as first columns trick
    M = np.random.randn(d, d)
    # remove components in span(U)
    M = M - U @ (U.T @ M)
    Q, _ = np.linalg.qr(M)
    # Q columns are orthonormal; keep those orthogonal to U
    # numeric: they should already be orthogonal
    return Q[:, : max(0, d - r)]

def make_lowrank_A(d, k, r, rng):
    """
    Construct A with effective rank ~ r by generating it from r orthonormal directions.
    """
    # Orthonormal basis for manifold
    G = rng.standard_normal((d, r))
    U, _ = np.linalg.qr(G)          # U: [d,r]
    coeff = rng.standard_normal((r, k))
    A = U @ coeff                    # [d,k], rank <= r
    return A, U

def run_case(name, A, a, **kwargs):
    out = manifold_adherence_normalized(A, a, **kwargs)
    print(f"\n=== {name} ===")
    print("A shape:", A.shape)
    print("||a||:", float(np.linalg.norm(a)))
    print("r_eff:", out["r_eff"])
    print("abs_residual:", out["abs_residual"])
    print("rel_residual:", out["rel_residual"])
    print("rel_energy:", out["rel_energy"])
    print("dimnorm_rel_energy:", out["dimnorm_rel_energy"])
    return out

def main():
    rng = np.random.default_rng(0)
    d = 20
    k = 30
    r = 3  # local manifold dim (effective rank)
    A, U = make_lowrank_A(d, k, r, rng)

    # Precompute orthogonal complement basis
    W = ortho_complement_basis(U)   # [d, d-r]
    assert W.shape[1] == d - r

    # ---- Case 1: Perfectly in-manifold (a in span(A)) ----
    c = rng.standard_normal(k)
    a_in = A @ c
    run_case("Case 1: perfect in-manifold (a = A c)", A, a_in, method="svd", svd_tol=1e-3)

    # ---- Case 2: Near-manifold (small orthogonal noise) ----
    noise_level = 1e-2
    z = rng.standard_normal(d - r)
    a_near = a_in + noise_level * (W @ z)
    run_case(f"Case 2: near-manifold (orthogonal noise={noise_level})", A, a_near, method="svd", svd_tol=1e-3)

    # ---- Case 3: Off-manifold (pure orthogonal direction) ----
    z = rng.standard_normal(d - r)
    a_off = W @ z
    run_case("Case 3: off-manifold (pure orthogonal)", A, a_off, method="svd", svd_tol=1e-3)

    # ---- Case 4: Mixture control: a = cos(theta)*u + sin(theta)*w ----
    # u in manifold, w orthogonal, sweep theta
    u = U @ rng.standard_normal(r)
    u = u / (np.linalg.norm(u) + 1e-12)
    w = W @ rng.standard_normal(d - r)
    w = w / (np.linalg.norm(w) + 1e-12)
    for theta_deg in [0, 15, 30, 45, 60, 75, 90]:
        theta = np.deg2rad(theta_deg)
        a_mix = np.cos(theta) * u + np.sin(theta) * w
        run_case(f"Case 4: angle mix theta={theta_deg}deg", A, a_mix, method="svd", svd_tol=1e-3)

    # ---- Case 5: k too large with full-rank A (degeneracy demo) ----
    # Make A_full rank in R^d by using k>=d random columns
    k2 = 50
    A_full = rng.standard_normal((d, k2))
    a_rand = rng.standard_normal(d)
    run_case("Case 5: degeneracy (A full-rank ~ R^d, expect ~0 residual)", A_full, a_rand, method="lstsq", svd_tol=1e-3)

    # ---- Case 6: Correlated neighbors (ill-conditioned A) ----
    # Columns almost the same direction -> effective rank ~1
    v = rng.standard_normal(d)
    v = v / (np.linalg.norm(v) + 1e-12)
    A_corr = np.stack([v + 1e-4 * rng.standard_normal(d) for _ in range(30)], axis=1)  # [d,k]
    a_rand = rng.standard_normal(d)
    run_case("Case 6: correlated A (effective rank ~1)", A_corr, a_rand, method="svd", svd_tol=1e-2)

    # ---- Case 7: Scale invariance check ----
    # Multiply a by big scalar: abs_residual scales, rel_* should not.
    a0 = a_off.copy()
    out1 = run_case("Case 7a: scale check (a)", A, a0, method="svd", svd_tol=1e-3)
    out2 = run_case("Case 7b: scale check (1000*a)", A, 1000 * a0, method="svd", svd_tol=1e-3)
    print("\nScale check differences:")
    print("abs_residual ratio:", out2["abs_residual"] / (out1["abs_residual"] + 1e-12))
    print("rel_residual diff:", out2["rel_residual"] - out1["rel_residual"])
    print("rel_energy diff:", out2["rel_energy"] - out1["rel_energy"])
    print("dimnorm_rel_energy diff:", out2["dimnorm_rel_energy"] - out1["dimnorm_rel_energy"])

if __name__ == "__main__":
    main()
