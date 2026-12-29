"""
Independent Numerical Verification & Sensitivity Suite for the 2D Via-OFF
Silicon Interposer Model (thermal_verification.py).

Checks:
  1. Mesh convergence: 60x30, 120x60, 240x120 (fixed physical regions & face-temp dT_TEG)
  2. Time-step convergence: 1x, 0.5x, 0.25x Crank-Nicolson dt refinement
  3. One-at-a-time material & boundary-condition sensitivity sweep
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

W, H = 600e-6, 120e-6

# Baseline Via-OFF parameters (SI units)
BASE = dict(
    k_si=148.0,   rcp_si=1.63e6,
    k_ox=1.4,     rcp_ox=1.61e6,
    k_teg=1.15,   rcp_teg=1.20e6,
    h_tim=1.0e5,  h_ref=5.0e5,
)


def assemble_2d(Nx, Ny, p):
    dx, dy = W / Nx, H / Ny
    x = (np.arange(Nx) + 0.5) * dx
    y = (np.arange(Ny) + 0.5) * dy

    k_grid = np.full((Ny, Nx), p["k_ox"])
    rcp_grid = np.full((Ny, Nx), p["rcp_ox"])

    # Silicon interposer (y < 100 um)
    k_grid[y < 100e-6, :] = p["k_si"]
    rcp_grid[y < 100e-6, :] = p["rcp_si"]

    # Left compute chiplet (0 <= x < 220 um, y >= 104 um)
    comp = (y[:, None] >= 104e-6) & (x[None, :] < 220e-6)
    k_grid[comp] = p["k_si"]
    rcp_grid[comp] = p["rcp_si"]

    # Fixed physical ring region (290 <= x < 310 um, 104 <= y < 108 um)
    # Symmetric around x = 300 um and cleanly aligned on 60x30, 120x60, 240x120
    ring_mask = (
        (y[:, None] >= 104e-6) & (y[:, None] < 108e-6)
        & (x[None, :] >= 290e-6) & (x[None, :] < 310e-6)
    )
    k_grid[ring_mask] = p["k_si"]
    rcp_grid[ring_mask] = p["rcp_si"]

    # Fixed physical mu-TEG region (320 <= x < 360 um, 104 <= y < 112 um)
    teg_i = np.where((x >= 320e-6) & (x < 360e-6))[0]
    teg_j = np.where((y >= 104e-6) & (y < 112e-6))[0]
    k_grid[np.ix_(teg_j, teg_i)] = p["k_teg"]
    rcp_grid[np.ix_(teg_j, teg_i)] = p["rcp_teg"]

    # Vectorized finite-volume assembly with harmonic-mean face conductivity
    N = Nx * Ny
    idx = np.arange(N).reshape((Ny, Nx))

    kh = 2.0 * k_grid[:, :-1] * k_grid[:, 1:] / (k_grid[:, :-1] + k_grid[:, 1:])
    Gh = (kh * (dy / dx)).ravel()
    ah, bh = idx[:, :-1].ravel(), idx[:, 1:].ravel()

    kv = 2.0 * k_grid[:-1, :] * k_grid[1:, :] / (k_grid[:-1, :] + k_grid[1:, :])
    Gv = (kv * (dx / dy)).ravel()
    av, bv = idx[:-1, :].ravel(), idx[1:, :].ravel()

    diag = np.zeros(N)
    np.add.at(diag, ah, Gh); np.add.at(diag, bh, Gh)
    np.add.at(diag, av, Gv); np.add.at(diag, bv, Gv)

    # Bottom Robin BC (heat sink at T = 0)
    R_bot = (dy / (2.0 * k_grid[0, :])) + (1.0 / p["h_tim"])
    np.add.at(diag, idx[0, :], dx / R_bot)

    # Cold reference rail Robin BC on top face of mu-TEG (T_ref = 0)
    jt = teg_j[-1]
    R_top = (dy / (2.0 * k_grid[jt, teg_i])) + (1.0 / p["h_ref"])
    np.add.at(diag, idx[jt, teg_i], dx / R_top)

    rows = np.concatenate([ah, bh, av, bv, np.arange(N)])
    cols = np.concatenate([bh, ah, bv, av, np.arange(N)])
    vals = np.concatenate([-Gh, -Gh, -Gv, -Gv, diag])

    K = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    C = sp.diags((rcp_grid * dx * dy).ravel(), format="csc")
    meta = dict(Nx=Nx, Ny=Ny, dx=dx, dy=dy, x=x, y=y, k_grid=k_grid,
                ring_mask=ring_mask, teg_i=teg_i, teg_j=teg_j, h_ref=p["h_ref"])
    return K, C, meta


def probe_face_temps(T_flat, m):
    T2d = T_flat.reshape((m["Ny"], m["Nx"]))
    T_ring = float(np.mean(T2d[m["ring_mask"]]))

    jb, jt, ti = m["teg_j"][0], m["teg_j"][-1], m["teg_i"]
    dy, kg, h_ref = m["dy"], m["k_grid"], m["h_ref"]

    # Exact bottom-face temperature of mu-TEG (y = 104 um)
    R_lo = dy / (2.0 * kg[jb - 1, ti]) + dy / (2.0 * kg[jb, ti])
    q_lo = (T2d[jb - 1, ti] - T2d[jb, ti]) / R_lo
    T_hot_face = float(np.mean(T2d[jb, ti] + q_lo * (dy / (2.0 * kg[jb, ti]))))

    # Exact top-face temperature of mu-TEG (y = 112 um)
    R_hi = dy / (2.0 * kg[jt, ti]) + 1.0 / h_ref
    q_hi = T2d[jt, ti] / R_hi
    T_cold_face = float(np.mean(q_hi / h_ref))

    return T_ring, T_hot_face - T_cold_face


def run_case(Nx=120, Ny=60, dt_scale=1.0, params=None):
    p = BASE if params is None else params
    K, C, m = assemble_2d(Nx, Ny, p)
    K_lu = spla.splu(K)

    # Near-ring 150 W/cm^2 burst (110 <= x < 220 um)
    P = np.zeros((Ny, Nx))
    qmask = (m["x"] >= 110e-6) & (m["x"] < 220e-6)
    P[-1, qmask] = (150.0 * 1e4) * m["dx"]
    P = P.ravel()

    T_inf = K_lu.solve(P)
    Tr_inf, dT_inf = probe_face_temps(T_inf, m)
    kappa = Tr_inf / dT_inf

    # Crank-Nicolson transient sweep (0 to 5.55 ms)
    base_stages = [(0.5e-6, 100), (5e-6, 100), (50e-6, 100)]
    stages = [(dt * dt_scale, int(round(n / dt_scale))) for dt, n in base_stages]

    T_curr = np.zeros(Nx * Ny)
    t_now = 0.0
    times, Tr_h, dT_h = [0.0], [0.0], [0.0]

    for dt, n_steps in stages:
        A_lu = spla.splu((C + 0.5 * dt * K).tocsc())
        B = (C - 0.5 * dt * K).tocsc()
        for _ in range(n_steps):
            T_curr = A_lu.solve(B.dot(T_curr) + dt * P)
            t_now += dt
            tr, dtt = probe_face_temps(T_curr, m)
            times.append(t_now); Tr_h.append(tr); dT_h.append(dtt)

    times = np.array(times)
    rn = np.array(Tr_h) / Tr_inf
    sn = np.array(dT_h) / dT_inf
    err = np.abs(rn - sn)

    tau_r = float(np.interp(1.0 - np.exp(-1.0), rn, times)) * 1e3
    tau_s = float(np.interp(1.0 - np.exp(-1.0), sn, times)) * 1e3
    peak_idx = int(np.argmax(err))
    return dict(kappa=kappa, tau_r=tau_r, tau_s=tau_s, rho=tau_s / tau_r,
                peak_pct=100.0 * float(err[peak_idx]),
                t_peak_us=float(times[peak_idx]) * 1e6,
                Tr_inf=Tr_inf, dT_inf=dT_inf)


print("=== 1. MESH CONVERGENCE (Via OFF, fixed physical regions, dt_scale=1.0) ===")
for Nx, Ny in [(60, 30), (120, 60), (240, 120)]:
    r = run_case(Nx, Ny, 1.0)
    print(f"{Nx:3d}x{Ny:<3d} | kappa={r['kappa']:.4f} | tau_r={r['tau_r']:.3f} ms | "
          f"tau_s={r['tau_s']:.3f} ms | rho={r['rho']:.4f} | "
          f"peak={r['peak_pct']:.3f}% @ {r['t_peak_us']:.1f} us")

print("\n=== 2. TIME-STEP CONVERGENCE (120x60 grid) ===")
for s in [1.0, 0.5, 0.25]:
    r = run_case(120, 60, s)
    print(f"dt x{s:<4.2f} | kappa={r['kappa']:.4f} | tau_r={r['tau_r']:.3f} ms | "
          f"tau_s={r['tau_s']:.3f} ms | rho={r['rho']:.4f} | "
          f"peak={r['peak_pct']:.3f}% @ {r['t_peak_us']:.1f} us")

print("\n=== 3. MATERIAL & BC SENSITIVITY SWEEP (120x60 grid) ===")
sweeps = [
    ("Baseline", dict()),
    ("k_ox = 1.1 W/mK (-21%)", dict(k_ox=1.1)),
    ("k_ox = 1.7 W/mK (+21%)", dict(k_ox=1.7)),
    ("k_teg = 0.9 W/mK (-22%)", dict(k_teg=0.9)),
    ("k_teg = 1.5 W/mK (+30%)", dict(k_teg=1.5)),
    ("k_si = 110 W/mK (~80 C)", dict(k_si=110.0)),
    ("h_tim = 0.5e5 (R=20 mm2K/W)", dict(h_tim=0.5e5)),
    ("h_tim = 2.0e5 (R=5 mm2K/W)",  dict(h_tim=2.0e5)),
    ("h_ref = 1.0e5 (R=10 mm2K/W)", dict(h_ref=1.0e5)),
    ("h_ref = 1.0e6 (R=1 mm2K/W)",  dict(h_ref=1.0e6)),
]
for label, override in sweeps:
    p = dict(BASE); p.update(override)
    r = run_case(120, 60, 1.0, p)
    print(f"{label:28s} | kappa={r['kappa']:.3f} | rho={r['rho']:.4f} | "
          f"peak={r['peak_pct']:.2f}% | 69pm/K 10K={69*10*r['peak_pct']/100:4.1f} pm")