"""Reproduces Tables 1-2 and Figure 2 of the paper (first-order model, not measurements)."""
import numpy as np

LAM, NG, DNDT = 1550e-9, 4.2, 1.86e-4      # m, group index, 1/K
S = 514e-6                                  # V/K per couple
S_T = LAM / NG * DNDT * 1e12                # pm/K, bare silicon
TOL = 0.1 * (LAM / 1e4) * 1e12              # pm, one tenth of linewidth at Q = 1e4

def s_v(vpil_vm, eta=1.0):
    """Tuning efficiency in pm/V, Equation (5)."""
    return eta * LAM**2 / (2 * NG * vpil_vm) * 1e12

print(f"s_T = {S_T:.1f} pm/K, tolerance = {TOL:.1f} pm")

print("\nTable 1: per-term limits")
for s in (S_T, 30.0, 15.0):
    print(f"{s:5.1f} pm/K  gain 10 K {100*TOL/(s*10):.2f} %  "
          f"gain 40 K {100*TOL/(s*40):.2f} %  reference {TOL/s:.2f} K")

print("\nTable 2: design cases (kappa = 1, eta = 1)")
cases = [("Si depletion", 2e-2, S_T), ("Intermediate", 5e-3, S_T),
         ("BTO/Si", 2.3e-3, S_T), ("Hybrid 30", 2.3e-3, 30.0),
         ("Hybrid 15", 2.3e-3, 15.0)]
for name, vpil, s in cases:
    ns = s / s_v(vpil)
    print(f"{name:13s} sV {s_v(vpil):6.1f} pm/V  NS {ns:.2f} V/K  N {ns/S:6.0f}  "
          f"V10 {10*ns:5.1f}  V40 {40*ns:6.1f}")

print("\nFigure 2: Monte Carlo yield (%)")
rng = np.random.default_rng(1)
M = 200_000

def yield_pct(s, sigma_gain, sigma_ref, excursion):
    eg = rng.normal(0, sigma_gain, M)
    ref = rng.normal(0, sigma_ref, M)
    offset = rng.normal(0, 3, M)            # pm
    dT = rng.uniform(-excursion / 2, excursion / 2, M)
    return 100 * np.mean(np.abs(s * (eg * dT + ref) + offset) <= TOL)

print("excursion_K, 69/2%, 69/0.5%, 30/2%, 15/2%")
for D in (2, 5, 10, 15, 20, 30, 40):
    row = [yield_pct(S_T, 0.02, 0.1, D), yield_pct(S_T, 0.005, 0.1, D),
           yield_pct(30, 0.02, 0.1, D), yield_pct(15, 0.02, 0.1, D)]
    print(D, ", ".join(f"{v:.1f}" for v in row))
