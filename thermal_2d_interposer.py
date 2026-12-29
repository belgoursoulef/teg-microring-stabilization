"""
2D Finite-Volume Transient Thermal Simulation of a 2.5D Photonic Interposer
with an Adjacent Micro-Thermoelectric Generator (mu-TEG).

Computes:
  1. Thermal transfer factor kappa = dT_ring / d(DeltaT_TEG) across 3 workload maps
  2. Spatial gain error spread eps_spatial due to moving hotspots (Tests H3)
  3. Transient thermal time constants tau_r, tau_s and peak dynamic residual (Tests H2)
  4. Updated Bulman (2016) resistance & Section 6 analytical step checks
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Domain & Material Stack (all SI units: meters, W/(m*K), J/(m^3*K))
# ---------------------------------------------------------------------------
W, H = 600e-6, 120e-6          # 600 um wide x 120 um tall 2D cross-section
Nx, Ny = 120, 60               # dx = 5 um, dy = 2 um
dx, dy = W / Nx, H / Ny
x = (np.arange(Nx) + 0.5) * dx
y = (np.arange(Ny) + 0.5) * dy

# Material properties: (k [W/(m*K)], rho*cp [J/(m^3*K)])
MAT_SI   = (148.0, 1.63e6)     # Silicon interposer / compute die / ring core
MAT_SIO2 = (1.4,   1.61e6)     # Buried oxide (BOX) & top cladding
MAT_TEG  = (1.15,  1.20e6)     # Bi2Te3 superlattice (avg k of 1.2 & 1.1 from Bulman 2016)

k_grid   = np.full((Ny, Nx), MAT_SIO2[0])
rcp_grid = np.full((Ny, Nx), MAT_SIO2[1])

# Layer 1: Silicon interposer (y = 0 to 100 um)
y_interposer = y < 100e-6
k_grid[y_interposer, :]   = MAT_SI[0]
rcp_grid[y_interposer, :] = MAT_SI[1]

# Layer 2: Buried oxide BOX (y = 100 to 104 um) -> already SiO2

# Layer 3a: Compute chiplet zone on left (x = 0 to 220 um, y = 104 to 120 um)
comp_mask = (y[:, None] >= 104e-6) & (x[None, :] <= 220e-6)
k_grid[comp_mask]   = MAT_SI[0]
rcp_grid[comp_mask] = MAT_SI[1]

# Layer 3b: Silicon microring core at x = 300 um, y = 104..106 um (above BOX)
ring_i = int(round(300e-6 / dx))
ring_j = 52   # exact cell center at y = 105 um (4 um BOX below ring)
k_grid[ring_j, ring_i]   = MAT_SI[0]
rcp_grid[ring_j, ring_i] = MAT_SI[1]

# Layer 3c: mu-TEG thin film (8 um thick: y = 104 to 112 um) placed adjacent to ring
# Placed at x = 315..355 um, bridging thermal tap (bottom) to regulated reference rail (top)
teg_x_mask = (x >= 315e-6) & (x <= 355e-6)
teg_y_mask = (y >= 104e-6) & (y < 112e-6)   # 4 cells = 8 um (~8.1 um in Bulman 2016)
teg_i_idx = np.where(teg_x_mask)[0]
teg_j_idx = np.where(teg_y_mask)[0]

for j in teg_j_idx:
    for i in teg_i_idx:
        k_grid[j, i]   = MAT_TEG[0]
        rcp_grid[j, i] = MAT_TEG[1]

# Thermal tap: silicon via through BOX directly beneath the mu-TEG hot side
# (Try setting USE_THERMAL_VIA = False to see how badly BOX degrades kappa!)
USE_THERMAL_VIA = False
if USE_THERMAL_VIA:
    box_j = np.where((y >= 100e-6) & (y < 104e-6))[0]
    for j in box_j:
        for i in teg_i_idx:
            k_grid[j, i]   = MAT_SI[0]
            rcp_grid[j, i] = MAT_SI[1]

# Boundary heat transfer coefficients to T_ref = 0 K
h_bottom_tim = 1.0e5   # Bottom package TIM to heat sink (R_TIM = 10 mm^2*K/W)
h_ref_rail   = 5.0e5   # Regulated cold reference rail atop mu-TEG (R = 2 mm^2*K/W)


# ---------------------------------------------------------------------------
# 2. Assemble Finite-Volume Conductance Matrix K and Capacity Vector C
# ---------------------------------------------------------------------------
def assemble_system():
    N = Nx * Ny
    rows, cols, vals = [], [], []
    diag = np.zeros(N)

    def idx(j, i):
        return j * Nx + i

    # Horizontal faces (harmonic mean conductivity)
    for j in range(Ny):
        for i in range(Nx - 1):
            k_h = 2.0 * k_grid[j, i] * k_grid[j, i + 1] / (k_grid[j, i] + k_grid[j, i + 1])
            G = k_h * (dy / dx)
            a, b = idx(j, i), idx(j, i + 1)
            diag[a] += G; diag[b] += G
            rows.extend([a, b]); cols.extend([b, a]); vals.extend([-G, -G])

    # Vertical faces (harmonic mean conductivity)
    for j in range(Ny - 1):
        for i in range(Nx):
            k_v = 2.0 * k_grid[j, i] * k_grid[j + 1, i] / (k_grid[j, i] + k_grid[j + 1, i])
            G = k_v * (dx / dy)
            a, b = idx(j, i), idx(j + 1, i)
            diag[a] += G; diag[b] += G
            rows.extend([a, b]); cols.extend([b, a]); vals.extend([-G, -G])

    # Bottom Robin boundary (y = 0 -> heat sink at T = 0)
    for i in range(Nx):
        R_tot = (dy / (2.0 * k_grid[0, i])) + (1.0 / h_bottom_tim)
        G_b = dx / R_tot
        diag[idx(0, i)] += G_b

    # Regulated reference rail boundary on top face of mu-TEG (T_ref = 0)
    j_top_teg = teg_j_idx[-1]
    for i in teg_i_idx:
        R_tot = (dy / (2.0 * k_grid[j_top_teg, i])) + (1.0 / h_ref_rail)
        G_r = dx / R_tot
        diag[idx(j_top_teg, i)] += G_r

    rows.extend(range(N)); cols.extend(range(N)); vals.extend(diag)
    K = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    C_vec = (rcp_grid * dx * dy).ravel()
    return K, sp.diags(C_vec, format="csc")


def make_power_vector(x_start_um, x_end_um, q_flux_w_cm2=100.0):
    """Inject heat flux (W/cm^2) along top surface of compute chiplet."""
    P = np.zeros((Ny, Nx))
    q_flux = q_flux_w_cm2 * 1e4  # convert W/cm^2 -> W/m^2
    mask = (x >= x_start_um * 1e-6) & (x <= x_end_um * 1e-6)
    P[-1, mask] = q_flux * dx    # power per unit depth [W/m]
    return P.ravel()


def extract_probes(T_flat):
    """Return T_ring and DeltaT_TEG across the mu-TEG hot and cold faces."""
    T2d = T_flat.reshape((Ny, Nx))
    T_ring = T2d[ring_j, ring_i]
    T_teg_hot  = np.mean(T2d[teg_j_idx[0],  teg_i_idx])
    T_teg_cold = np.mean(T2d[teg_j_idx[-1], teg_i_idx])
    return T_ring, T_teg_hot - T_teg_cold, T2d


# ---------------------------------------------------------------------------
# 3. Run Steady-State Workload Sweep (Tests H3: kappa & Spatial Spread)
# ---------------------------------------------------------------------------
K, C = assemble_system()
K_lu = spla.splu(K)

workloads = [
    ("Uniform chiplet (0-220 um)",    0, 220, 100.0),
    ("Far hotspot    (0-110 um)",     0, 110, 150.0),
    ("Near hotspot (110-220 um)",   110, 220, 150.0),
    ("Right-side hotspot (420-530 um)", 420, 530, 150.0),
]

print("=== STEADY-STATE WORKLOAD SWEEP (kappa extraction) ===")
kappas = []
for name, x0, x1, q in workloads:
    P = make_power_vector(x0, x1, q)
    T_ss = K_lu.solve(P)
    Tr, dT_teg, T2d = extract_probes(T_ss)
    kappa = Tr / dT_teg
    kappas.append(kappa)
    print(f"{name:28s} | T_ring = {Tr:6.2f} K | dT_TEG = {dT_teg:6.2f} K | kappa = {kappa:.3f}")

kappa_mean = np.mean(kappas)
eps_spatial = (max(kappas) - min(kappas)) / (2.0 * kappa_mean)
print(f"--> Mean kappa = {kappa_mean:.3f}, workload-induced gain spread = +/-{100*eps_spatial:.2f}%\n")


# ---------------------------------------------------------------------------
# 4. Run Transient Step Response via Crank-Nicolson (Tests H2: tau_r vs tau_s)
# ---------------------------------------------------------------------------
P_step = make_power_vector(110, 220, 150.0)   # Worst-case fast near-ring burst
T_inf = K_lu.solve(P_step)
Tr_inf, dT_teg_inf, T2d_inf = extract_probes(T_inf)

# Multi-stage time grid: fine resolution at early times (0.5 us -> 20 us -> 200 us)
stages = [(0.5e-6, 100), (5e-6, 100), (50e-6, 100)]  # covers 0 to 5.55 ms
times, Tr_hist, dT_hist = [0.0], [0.0], [0.0]
T_curr = np.zeros(Nx * Ny)
t_now = 0.0

for dt, n_steps in stages:
    A = (C + 0.5 * dt * K).tocsc()
    B = (C - 0.5 * dt * K).tocsc()
    A_lu = spla.splu(A)
    for _ in range(n_steps):
        rhs = B.dot(T_curr) + dt * P_step
        T_curr = A_lu.solve(rhs)
        t_now += dt
        tr, dtt, _ = extract_probes(T_curr)
        times.append(t_now)
        Tr_hist.append(tr)
        dT_hist.append(dtt)

times = np.array(times)
r_norm = np.array(Tr_hist) / Tr_inf
s_norm = np.array(dT_hist) / dT_teg_inf
dyn_err = np.abs(r_norm - s_norm)

# Extract 63.2% rise times (1 - 1/e)
tau_r = np.interp(1 - np.exp(-1), r_norm, times)
tau_s = np.interp(1 - np.exp(-1), s_norm, times)
rho_sim = tau_s / tau_r
peak_pct = 100.0 * np.max(dyn_err)
t_peak = times[np.argmax(dyn_err)]

print("=== TRANSIENT STEP RESPONSE (Near-ring 150 W/cm^2 burst) ===")
print(f"tau_r (ring 63.2%)     = {tau_r*1e6:7.2f} us")
print(f"tau_s (mu-TEG 63.2%)   = {tau_s*1e6:7.2f} us")
print(f"Ratio rho = tau_s/tau_r = {rho_sim:.3f}")
print(f"Peak normalized dynamic residual = {peak_pct:.2f}% at t = {t_peak*1e6:.1f} us")
print(f"Peak detuning (bare Si 69 pm/K, 10 K step) = {69.0 * 10.0 * peak_pct / 100:.1f} pm (limit: 15.5 pm)")
print(f"Peak detuning (hybrid 15 pm/K, 10 K step)  = {15.0 * 10.0 * peak_pct / 100:.1f} pm (limit: 15.5 pm)\n")


# ---------------------------------------------------------------------------
# 5. Reproducibility Extension: Bulman (2016) Exact Contact Resistance Check
# ---------------------------------------------------------------------------
L_leg = 8.1e-6
A_leg = (20e-6) ** 2
R_bulk = (1.02e-5 + 1.37e-5) * L_leg / A_leg
R_cont_optimistic = 4 * 2.68e-11 / A_leg                  # n-type contact only
R_cont_actual     = (2 * 2.68e-11 + 2 * 1.36e-10) / A_leg # separate n & p contacts (Bulman Table 2)

print("=== SECTION 7.2 RESISTANCE CHECK (1,070 couples, 20x20 um legs) ===")
print(f"Using n-type contact only: R_TEG = {1070*(R_bulk + R_cont_optimistic)/1e3:.2f} kOhm")
print(f"Using actual n+p contacts: R_TEG = {1070*(R_bulk + R_cont_actual)/1e3:.2f} kOhm")

# ---------------------------------------------------------------------------
# 6. Plot Steady-State Temperature Field & Transient Tracking Error
# ---------------------------------------------------------------------------
kappa_plot = Tr_inf / dT_teg_inf

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

im = ax1.imshow(T2d_inf, origin="lower", aspect="auto",
                extent=[0, W*1e6, 0, H*1e6], cmap="inferno")
ax1.plot(x[ring_i]*1e6, y[ring_j]*1e6, "co", markersize=7, label="Microring")
ax1.axvspan(315, 355, ymin=104/120, ymax=112/120, color="lime", alpha=0.5, label=r"$\mu$-TEG")
ax1.set_xlabel(r"Lateral position $x$ ($\mu$m)")
ax1.set_ylabel(r"Height $y$ ($\mu$m)")
ax1.set_title(rf"Steady-State $T(x,y)$ [Near Hotspot, $\kappa={kappa_plot:.2f}$]")
ax1.legend(loc="lower right")
plt.colorbar(im, ax=ax1, label=r"$\Delta T$ (K)")

ax2.plot(times * 1e3, r_norm, label="Ring normalized rise")
ax2.plot(times * 1e3, s_norm, "--", label=r"$\mu$-TEG normalized rise")
ax2.plot(times * 1e3, dyn_err * 10, label=r"$10\times$ Dynamic residual $|r - s|$")
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("Normalized response")
ax2.set_title(rf"Transient Tracking ($\rho={rho_sim:.3f}$, peak err$={peak_pct:.2f}\%$)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("thermal_2d_results.png", dpi=300)