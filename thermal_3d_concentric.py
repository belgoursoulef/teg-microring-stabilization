"""
Coarse 3D Finite-Volume Steady-State Comparison:
Side-by-Side vs. Concentric-Frame mu-TEG in a Dual-Chiplet 2.5D Package.

Both layouts occupy an identical footprint (4,800 um^2 = 12 xy-cells) on top of
a 4 um SiO2 BOX, flanked by full 3D silicon compute chiplets on both sides.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Domain: 600 x 600 x 120 um, non-uniform z-grid resolving 4 um BOX
Nx, Ny = 30, 30
dx, dy = 20e-6, 20e-6
dz = np.array([20e-6, 20e-6, 20e-6, 20e-6, 20e-6, 4e-6, 4e-6, 4e-6, 8e-6])
Nz = len(dz)

x = (np.arange(Nx) + 0.5) * dx
y = (np.arange(Ny) + 0.5) * dy
z_edges = np.concatenate([[0.0], np.cumsum(dz)])

K_SI, K_OX, K_TEG = 148.0, 1.4, 1.15
H_TIM, H_REF = 1.0e5, 5.0e5

# Silicon ring region: centered at (300, 300) um, layer iz=6 (104..108 um)
ring_xy = (
    (x[None, :] >= 280e-6) & (x[None, :] < 320e-6)
    & (y[:, None] >= 280e-6) & (y[:, None] < 320e-6)
)


def make_teg_mask(layout):
    if layout == "side_by_side":
        # 2 x 6 = 12 cells placed on +x side (320..360 um, 240..360 um)
        return (
            (x[None, :] >= 320e-6) & (x[None, :] < 360e-6)
            & (y[:, None] >= 240e-6) & (y[:, None] < 360e-6)
        )
    elif layout == "concentric":
        # Square frame around ring: 4x4 outer - 2x2 inner = 12 cells
        outer = (
            (x[None, :] >= 260e-6) & (x[None, :] < 340e-6)
            & (y[:, None] >= 260e-6) & (y[:, None] < 340e-6)
        )
        return outer & (~ring_xy)
    raise ValueError(layout)


def assemble_3d(layout):
    k = np.full((Nz, Ny, Nx), K_OX)
    # Silicon interposer (iz = 0..4 -> z = 0..100 um)
    k[:5, :, :] = K_SI
    # Dual silicon compute chiplets above BOX (iz = 6..8 -> z = 104..120 um)
    left_chip = x < 200e-6
    right_chip = x >= 400e-6
    k[6:, :, left_chip] = K_SI
    k[6:, :, right_chip] = K_SI

    # Ring core & mu-TEG (iz = 6..7 -> z = 104..112 um)
    k[6, ring_xy] = K_SI
    teg_xy = make_teg_mask(layout)
    k[6:8, teg_xy] = K_TEG

    N = Nz * Ny * Nx
    idx = np.arange(N).reshape((Nz, Ny, Nx))

    # X-faces
    Rx = dx / (2.0 * k[:, :, :-1]) + dx / (2.0 * k[:, :, 1:])
    Gx = ((dy * dz[:, None, None]) / Rx).ravel()
    ax, bx = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()

    # Y-faces
    Ry = dy / (2.0 * k[:, :-1, :]) + dy / (2.0 * k[:, 1:, :])
    Gy = ((dx * dz[:, None, None]) / Ry).ravel()
    ay, by = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()

    # Z-faces (exact non-uniform spacing)
    dz_lo = dz[:-1, None, None]
    dz_hi = dz[1:, None, None]
    Rz = dz_lo / (2.0 * k[:-1, :, :]) + dz_hi / (2.0 * k[1:, :, :])
    Gz = ((dx * dy) / Rz).ravel()
    az, bz = idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()

    diag = np.zeros(N)
    for a, b, g in [(ax, bx, Gx), (ay, by, Gy), (az, bz, Gz)]:
        np.add.at(diag, a, g)
        np.add.at(diag, b, g)

    # Bottom Robin BC (iz = 0 -> heat sink at T = 0)
    Rb = dz[0] / (2.0 * k[0, :, :]) + 1.0 / H_TIM
    np.add.at(diag, idx[0, :, :].ravel(), ((dx * dy) / Rb).ravel())

    # Top face of mu-TEG (iz = 7 -> regulated reference rail at T_ref = 0)
    Rr = dz[7] / (2.0 * k[7, teg_xy]) + 1.0 / H_REF
    np.add.at(diag, idx[7, teg_xy].ravel(), (dx * dy) / Rr)

    rows = np.concatenate([ax, bx, ay, by, az, bz, np.arange(N)])
    cols = np.concatenate([bx, ax, by, ay, bz, az, np.arange(N)])
    vals = np.concatenate([-Gx, -Gx, -Gy, -Gy, -Gz, -Gz, diag])
    K = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    return K, k, teg_xy


def evaluate_3d(layout, workloads):
    K, k, teg_xy = assemble_3d(layout)
    M = sp.diags(1.0 / K.diagonal(), format="csc")

    print(f"\n=== 3D DUAL-CHIPLET: {layout.upper()} (4,800 um^2 mu-TEG) ===")
    kappas = []
    for name, q_mask, q_w_cm2 in workloads:
        P = np.zeros((Nz, Ny, Nx))
        q_mask = np.broadcast_to(q_mask, (Ny, Nx))
        P[-1, q_mask] = (q_w_cm2 * 1e4) * dx * dy
        T_flat, info = spla.cg(K, P.ravel(), M=M, rtol=1e-9, maxiter=5000)
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        T = T_flat.reshape((Nz, Ny, Nx))

        T_ring = float(np.mean(T[6, ring_xy]))

        # Exact face temperatures across z = 104..112 um
        R_lo = dz[5] / (2.0 * k[5, teg_xy]) + dz[6] / (2.0 * k[6, teg_xy])
        q_lo = (T[5, teg_xy] - T[6, teg_xy]) / R_lo
        T_hot = float(np.mean(T[6, teg_xy] + q_lo * (dz[6] / (2.0 * k[6, teg_xy]))))

        R_hi = dz[7] / (2.0 * k[7, teg_xy]) + 1.0 / H_REF
        q_hi = T[7, teg_xy] / R_hi
        T_cold = float(np.mean(q_hi / H_REF))

        dT_teg = T_hot - T_cold
        kap = T_ring / dT_teg
        kappas.append(kap)
        print(f"{name:30s} | T_ring={T_ring:5.2f} K | dT_TEG={dT_teg:5.2f} K | kappa={kap:.4f}")

    spread = 100.0 * (max(kappas) - min(kappas)) / (2.0 * np.mean(kappas))
    print(f"--> Mean kappa = {np.mean(kappas):.4f}, 3D workload spread = +/-{spread:.2f}%")


workloads = [
    ("Left chiplet full (150 W/cm2)",  (x[None, :] < 200e-6) & np.ones((Ny, 1), dtype=bool), 150.0),
    ("Right chiplet full (150 W/cm2)", (x[None, :] >= 400e-6) & np.ones((Ny, 1), dtype=bool), 150.0),
    ("Left-front quad (150 W/cm2)",    (x[None, :] < 200e-6) & (y[:, None] < 300e-6), 150.0),
    ("Right-back quad (150 W/cm2)",    (x[None, :] >= 400e-6) & (y[:, None] >= 300e-6), 150.0),
    ("Both chiplets (75 W/cm2 each)", ((x[None, :] < 200e-6) | (x[None, :] >= 400e-6)) & np.ones((Ny, 1), dtype=bool), 75.0),
]

evaluate_3d("side_by_side", workloads)
evaluate_3d("concentric", workloads)