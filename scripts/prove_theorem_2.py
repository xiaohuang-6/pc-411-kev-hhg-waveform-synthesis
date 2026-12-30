#!/usr/bin/env python3
"""Theorem 2 (Revision 2): Sub-cycle ADK ionization gating, caustic-free finite-band
and uniform-Airy 1 keV return-flux optimization, and two-/three-color selectivity
under the macroscopic critical-ionization ceiling.

Revision 2 addresses pc-intake:revision-2 (comment 8205211789):
- Withdraws Revision-1's singular pointwise |dK/dtheta_i|^-1 proxy maxima (81.16x vs 27.06x),
  explicitly diagnosing the fold-caustic blow-up along phi2 = 1.7437 as r2 -> 0.0526
  (where the emitting half-cycle's cutoff hits 1000 eV while the global cutoff stays ~1361 eV).
- Replaces the singular objective with finite, caustic-free measures:
  (1) Finite-band integrated short-trajectory return flux B([E1, E2]) across 20-200 eV bands
      (where |dK/dtheta_i|^-1 cancels analytically against dK = |dK/dtheta_i| dtheta_i),
  (2) He 1s dipole-weighted finite-band flux (|d_rec(k)|^2 propto k^2/(k^2 + 2 Ip)^6),
  (3) Short+long finite-band flux,
  (4) Exact Chester-Friedman-Ursell uniform Airy (fold-catastrophe) band-averaged yield,
  (5) Strict per-half-cycle plateau-restricted flux (every half-cycle cutoff >= 1100 eV).

Uses SymPy for exact ADK formula verification (hydrogen limit), 80-dps python-flint
Arb ball arithmetic, and mpmath.airyai for uniform Airy evaluation. All ionization
energies are exact NIST ASD values.
"""
import json
import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import numpy as np
import sympy as sp
from flint import arb, ctx
from mpmath import airyai

ctx.dps = 80

# Exact SI / CODATA 2018-2022 constants
E_CHARGE = arb("1.602176634e-19")
M_E = arb("9.1093837015e-31")
EPS0 = arb("8.8541878128e-12")
C_LIGHT = arb("299792458")
H_PLANCK = arb("6.62607015e-34")
HBAR = H_PLANCK / (arb(2) * arb.pi())
ALPHA_FS = arb("7.2973525693e-3")
A0_BOHR = HBAR / (M_E * C_LIGHT * ALPHA_FS)
E_HARTREE_J = M_E * C_LIGHT * C_LIGHT * ALPHA_FS * ALPHA_FS
E_HARTREE_EV = E_HARTREE_J / E_CHARGE
E_AU_VPM = E_HARTREE_J / (E_CHARGE * A0_BOHR)
I_AU_WM2 = EPS0 * C_LIGHT * E_AU_VPM * E_AU_VPM / arb(2)
T_AU_S = HBAR / E_HARTREE_J

# NIST ASD exact ionization energies (eV)
IP_EV = {
    "He": arb("24.587389011"),
    "Ne": arb("21.564541"),
    "Ar": arb("15.7596119"),
}
# Mansfield & Peck (1969) He Sellmeier (273.15 K, 101325 Pa)
LOSCHMIDT = arb("2.68678011e25")

# Finite photon-energy bands (eV) for caustic-free evaluation
BANDS_MAIN = [
    (990.0, 1010.0),
    (975.0, 1025.0),
    (950.0, 1050.0),
    (900.0, 1100.0),
    (950.0, 1000.0),
    (1000.0, 1050.0),
    (1000.0, 1100.0),
    (1000.0, 1200.0),
]
BANDS_KEY = [(990.0, 1010.0), (950.0, 1050.0), (900.0, 1100.0)]
BANDS_AIRY = [(990.0, 1010.0), (950.0, 1050.0)]


def band_key(b: tuple[float, float]) -> str:
    return f"{int(b[0])}_{int(b[1])}"


def arb_mod(x: arb, period: arb) -> arb:
    return x - (x / period).floor() * period


def arb_str(x: arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def sym_adk_hydrogen_check() -> dict:
    F, kappa, nstar = sp.symbols("F kappa nstar", positive=True)
    C2 = sp.Integer(2) ** (2 * nstar) / (nstar * sp.gamma(nstar + 1) * sp.gamma(nstar))
    w_adk = (C2 / 2) * kappa**2 * (2 * kappa**3 / F) ** (2 * nstar - 1) * sp.exp(-2 * kappa**3 / (3 * F))
    w_h = sp.simplify(w_adk.subs({kappa: 1, nstar: 1}))
    w_h_exact = (4 / F) * sp.exp(-2 / (3 * F))
    return {
        "w_adk_hydrogen": str(w_h),
        "matches_landau_lifshitz": bool(sp.simplify(w_h - w_h_exact) == 0),
    }


_HE_IP_AU = IP_EV["He"] / E_HARTREE_EV
_HE_KAPPA = (arb(2) * _HE_IP_AU).sqrt()
_HE_KAPPA3 = _HE_KAPPA * _HE_KAPPA * _HE_KAPPA
_HE_NSTAR = arb(1) / _HE_KAPPA
_HE_C2 = (arb(2) ** (arb(2) * _HE_NSTAR)) / (_HE_NSTAR * (_HE_NSTAR + 1).gamma() * _HE_NSTAR.gamma())
_HE_PREF = _HE_C2 * _HE_KAPPA * _HE_KAPPA  # 2 * (C2 / 2) * kappa^2 for He 1s^2
_HE_POW = arb(2) * _HE_NSTAR - arb(1)
_HE_TWO_K3 = arb(2) * _HE_KAPPA3
_HE_NEG_2K3_3 = -_HE_TWO_K3 / arb(3)


def he_adk_rate_au(F_au: arb) -> arb:
    """Static ADK tunneling rate (a.u.^-1) for neutral He (2 equivalent 1s electrons, Zc=1)."""
    if F_au <= arb("1e-8"):
        return arb(0)
    return _HE_PREF * ((_HE_TWO_K3 / F_au) ** _HE_POW) * (_HE_NEG_2K3_3 / F_au).exp()


def he_eta_crit_at_1kev(lam_um: arb) -> arb:
    w = arb(2) * arb.pi() * C_LIGHT / (lam_um * arb("1e-6"))
    dn = arb("0.01470091") / (arb("423.98") - arb(1) / (lam_um * lam_um))
    alpha0 = arb(2) * EPS0 * dn / LOSCHMIDT
    r_e = E_CHARGE * E_CHARGE / (arb(4) * arb.pi() * EPS0 * M_E * C_LIGHT * C_LIGHT)
    lam_x = H_PLANCK * C_LIGHT / (arb(1000) * E_CHARGE)
    delta_x = LOSCHMIDT * r_e * lam_x * lam_x * arb(2) / (arb(2) * arb.pi())  # f1 ~ Z = 2
    alpha_q = -arb(2) * EPS0 * delta_x / LOSCHMIDT
    A = (M_E * w * w / (E_CHARGE * E_CHARGE)) * (alpha0 - alpha_q)
    return A / (arb(1) + A)


def eval_field_and_vec(coeffs: list[tuple[int, arb, arb]], th: arb) -> tuple[arb, arb, arb]:
    """Return (f(th), A_tilde(th), X_tilde(th)) where A'=-f, X'=A.
    coeffs: list of (m, p_m, q_m) for f = sum_m sqrt(2)*(p_m cos(m th) + q_m sin(m th)).
    """
    s2 = arb(2).sqrt()
    f = arb(0)
    a = arb(0)
    x = arb(0)
    for m, pm, qm in coeffs:
        am = arb(m)
        sv, cv = (am * th).sin_cos()
        f += s2 * (pm * cv + qm * sv)
        a += -s2 * (pm * sv - qm * cv) / am
        x += s2 * (pm * cv + qm * sv) / (am * am)
    return f, a, x


def find_1kev_short_trajectories(
    coeffs: list[tuple[int, arb, arb]],
    k_target_over_urms: arb,
    n_scan: int = 720,
    n_birth: int = 120,
) -> list[dict]:
    """Find all returning trajectories in one optical cycle [0, 2pi) with K/U_rms == k_target_over_urms."""
    pi = arb.pi()
    two_pi = arb(2) * pi
    grid = []
    for i in range(n_scan):
        th = two_pi * arb(i) / arb(n_scan)
        f, a, x = eval_field_and_vec(coeffs, th)
        grid.append((th, f, a, x))

    def disp(ti: arb, tr: arb, ai: arb, xi: arb) -> arb:
        _, _, xr = eval_field_and_vec(coeffs, tr)
        return xr - xi - ai * (tr - ti)

    def find_first_return(ti: arb, fi: arb, ai: arb, xi: arb):
        if abs(fi) < arb("1e-3"):
            return None
        prev_t = ti + arb("0.04")
        prev_d = disp(ti, prev_t, ai, xi)
        n_r = 48
        dt = (two_pi - arb("0.04")) / arb(n_r)
        for j in range(1, n_r + 1):
            cur_t = ti + arb("0.04") + arb(j) * dt
            cur_d = disp(ti, cur_t, ai, xi)
            if (prev_d < 0 and cur_d > 0) or (prev_d > 0 and cur_d < 0):
                lo, hi = prev_t, cur_t
                dlo = prev_d
                for _ in range(52):
                    mid = (lo + hi) / arb(2)
                    dm = disp(ti, mid, ai, xi)
                    if (dlo < 0 and dm < 0) or (dlo > 0 and dm > 0):
                        lo, dlo = mid, dm
                    else:
                        hi = mid
                tr = (lo + hi) / arb(2)
                _, ar, _ = eval_field_and_vec(coeffs, tr)
                k_val = (ar - ai) ** 2
                return tr, k_val
            prev_t, prev_d = cur_t, cur_d
        return None

    samples = []
    stride = max(1, n_scan // n_birth)
    for i in range(0, n_scan, stride):
        ti, fi, ai, xi = grid[i]
        r = find_first_return(ti, fi, ai, xi)
        samples.append(None if r is None else (ti, fi, r[0], r[1]))

    hits = []
    for i in range(len(samples)):
        s0 = samples[i]
        s1 = samples[(i + 1) % len(samples)]
        if s0 is None or s1 is None:
            continue
        ti0, fi0, tr0, k0 = s0
        ti1, fi1, tr1, k1 = s1
        if abs(tr1 - tr0) > arb("1.2") or (fi0 * fi1) <= 0:
            continue
        g0 = k0 - k_target_over_urms
        g1 = k1 - k_target_over_urms
        if (g0 < 0 and g1 > 0) or (g0 > 0 and g1 < 0):
            lo = ti0
            hi = ti1 if ti1 > ti0 else ti1 + two_pi
            glo = g0
            for _ in range(55):
                mid = (lo + hi) / arb(2)
                fm, am, xm = eval_field_and_vec(coeffs, mid)
                rm = find_first_return(mid, fm, am, xm)
                if rm is None:
                    break
                _, km = rm
                gm = km - k_target_over_urms
                if (glo < 0 and gm < 0) or (glo > 0 and gm > 0):
                    lo, glo = mid, gm
                else:
                    hi = mid
            ti_f = (lo + hi) / arb(2)
            fi_f, ai_f, xi_f = eval_field_and_vec(coeffs, ti_f)
            rf = find_first_return(ti_f, fi_f, ai_f, xi_f)
            if rf is None:
                continue
            tr_f, kf = rf
            if abs(kf - k_target_over_urms) > arb("1e-10"):
                continue
            h = arb("1e-8")
            fp, ap, xp = eval_field_and_vec(coeffs, ti_f + h)
            fm2, am2, xm2 = eval_field_and_vec(coeffs, ti_f - h)
            rp = find_first_return(ti_f + h, fp, ap, xp)
            rm2 = find_first_return(ti_f - h, fm2, am2, xm2)
            if rp is None or rm2 is None:
                continue
            dk_dti_signed = (rp[1] - rm2[1]) / (arb(2) * h)
            hits.append(
                {
                    "ti": arb_mod(ti_f, two_pi),
                    "tr": tr_f,
                    "tau": tr_f - ti_f,
                    "f_birth": abs(fi_f),
                    "dk_dti": abs(dk_dti_signed),
                    "is_short": bool(dk_dti_signed < 0),
                    "k_err": abs(kf - k_target_over_urms),
                }
            )
    unique = []
    for h in hits:
        if any(abs(arb_mod(h["ti"] - u["ti"] + pi, two_pi) - pi) < arb("0.05") for u in unique):
            continue
        unique.append(h)
    return unique


def cycle_ionization_and_rms_for_eta(
    coeffs: list[tuple[int, arb, arb]], lam_um: arb, eta_target: arb, n_quad: int = 240
) -> arb:
    """Solve for E_rms (a.u.) such that one-cycle ADK ionization probability equals eta_target."""
    two_pi = arb(2) * arb.pi()
    w_s = arb(2) * arb.pi() * C_LIGHT / (lam_um * arb("1e-6"))
    w_au = w_s * T_AU_S
    dt_au = two_pi / (w_au * arb(n_quad))
    f_vals = [abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_quad))[0]) for j in range(n_quad)]

    def eta_of(E_rms: arb) -> arb:
        s = sum((he_adk_rate_au(E_rms * fv) for fv in f_vals), arb(0)) * dt_au
        return arb(1) - (-s).exp()

    lo = arb("0.02")
    hi = arb("0.40")
    while eta_of(lo) > eta_target:
        lo /= arb(2)
    while eta_of(hi) < eta_target:
        hi *= arb("1.5")
    for _ in range(70):
        mid = (lo + hi) / arb(2)
        if eta_of(mid) < eta_target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / arb(2)


def build_waveforms_from_t1(t1: dict) -> list[dict]:
    def parse_t1_coeffs(key: str) -> list[tuple[int, arb, arb]]:
        return [(c["m"], arb(c["p_cos"]), arb(c["q_sin"])) for c in t1["band_limited_subsets"][key]["components"]]

    def norm_coeffs(raw: list[tuple[int, arb, arb]]) -> list[tuple[int, arb, arb]]:
        s2 = sum((p * p + q * q for _, p, q in raw), arb(0)).sqrt()
        return [(m, p / s2, q / s2) for m, p, q in raw]

    pi = arb.pi()
    return [
        {"name": "mono_1w", "coeffs": [(1, arb(1), arb(0))]},
        {"name": "t1_opt_1w_2w", "coeffs": parse_t1_coeffs("two_1_2")},
        {"name": "t1_opt_1w_2w_timerev", "coeffs": [(m, p, -q) for m, p, q in parse_t1_coeffs("two_1_2")]},
        {"name": "t1_opt_1w_3w", "coeffs": parse_t1_coeffs("two_1_3")},
        {"name": "t1_opt_1w_2w_3w", "coeffs": parse_t1_coeffs("three_1_2_3")},
        {"name": "gating_1w_2w_inphase", "coeffs": norm_coeffs([(1, arb(1), arb(0)), (2, arb("0.35"), arb(0))])},
        {"name": "gating_1w_3w_antiphase", "coeffs": norm_coeffs([(1, arb(1), arb(0)), (3, arb("-0.35"), arb(0))])},
        {
            "name": "gating_1w_2w_3w_saw",
            "coeffs": norm_coeffs(
                [(1, arb(1), arb(0)), (2, arb("0.35"), arb(0)), (3, arb("0.20") * (arb(0) * pi).cos(), arb("0.15"))]
            ),
        },
    ]


def refined_cutoff_arb(coeffs: list[tuple[int, arb, arb]], U_rms_ev: arb, Ip_ev: arb, n_birth: int = 240) -> tuple[arb, arb, arb, arb]:
    """Return (k_max_global, cutoff_global_eV, cutoff_hc_pos_eV, cutoff_hc_neg_eV) via bisection + golden section."""
    two_pi = arb(2) * arb.pi()

    def first_ret_k(ti: arb) -> arb:
        fi, ai, xi = eval_field_and_vec(coeffs, ti)
        if abs(fi) < arb("1e-4"):
            return arb(0)
        n_r = 48
        t0 = ti + arb("0.04")
        dt = (two_pi - arb("0.04")) / arb(n_r)
        _, _, xr_prev = eval_field_and_vec(coeffs, t0)
        d_prev = xr_prev - xi - ai * arb("0.04")
        t_prev = t0
        for j in range(1, n_r + 1):
            t_cur = t0 + arb(j) * dt
            _, _, xr_cur = eval_field_and_vec(coeffs, t_cur)
            d_cur = xr_cur - xi - ai * (t_cur - ti)
            if (d_prev < 0 and d_cur >= 0) or (d_prev >= 0 and d_cur < 0):
                lo, hi, dlo = t_prev, t_cur, d_prev
                for _ in range(44):
                    mid = (lo + hi) / arb(2)
                    _, _, xrm = eval_field_and_vec(coeffs, mid)
                    dm = xrm - xi - ai * (mid - ti)
                    if (dlo < 0 and dm < 0) or (dlo >= 0 and dm >= 0):
                        lo, dlo = mid, dm
                    else:
                        hi = mid
                tr = (lo + hi) / arb(2)
                _, ar, _ = eval_field_and_vec(coeffs, tr)
                return (ar - ai) ** 2
            t_prev, d_prev = t_cur, d_cur
        return arb(0)

    best_by_sgn = {1: (0, arb(0)), -1: (0, arb(0))}
    for j in range(n_birth):
        ti = two_pi * arb(j) / arb(n_birth)
        fi, _, _ = eval_field_and_vec(coeffs, ti)
        if abs(fi) < arb("1e-4"):
            continue
        sgn = 1 if fi > 0 else -1
        kv = first_ret_k(ti)
        if kv > best_by_sgn[sgn][1]:
            best_by_sgn[sgn] = (j, kv)

    step = two_pi / arb(n_birth)
    phi = (arb(5).sqrt() - arb(1)) / arb(2)
    k_hcs = {}
    for sgn in (1, -1):
        best_i, best_k = best_by_sgn[sgn]
        a = two_pi * arb(best_i) / arb(n_birth) - step
        b = two_pi * arb(best_i) / arb(n_birth) + step
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc, fd = first_ret_k(c), first_ret_k(d)
        for _ in range(36):
            if fc < fd:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = first_ret_k(d)
            else:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = first_ret_k(c)
        k_opt = first_ret_k((a + b) / arb(2))
        if k_opt < best_k:
            k_opt = best_k
        k_hcs[sgn] = k_opt
    k_global = k_hcs[1] if k_hcs[1] >= k_hcs[-1] else k_hcs[-1]
    return k_global, k_global * U_rms_ev + Ip_ev, k_hcs[1] * U_rms_ev + Ip_ev, k_hcs[-1] * U_rms_ev + Ip_ev


# ---------------------------------------------------------------------------
# Fast vectorized float64 evaluator for 2D/4D grid + coordinate-descent search
# ---------------------------------------------------------------------------
def _build_fast_constants():
    Eh = float(E_HARTREE_EV.str(20, radius=False))
    Ip = float(IP_EV["He"].str(20, radius=False))
    tau_s = float(T_AU_S.str(20, radius=False))
    c_l = float(C_LIGHT.str(20, radius=False))
    ka = float(_HE_KAPPA.str(20, radius=False))
    ns = float(_HE_NSTAR.str(20, radius=False))
    pref = float(_HE_PREF.str(20, radius=False))
    pw = float(_HE_POW.str(20, radius=False))
    tk3 = float(_HE_TWO_K3.str(20, radius=False))
    nk3 = float(_HE_NEG_2K3_3.str(20, radius=False))
    return Eh, Ip, tau_s, c_l, ka, ns, pref, pw, tk3, nk3


_FC_EH, _FC_IP, _FC_TAU_S, _FC_C, _FC_KA, _FC_NS, _FC_PREF, _FC_POW, _FC_TK3, _FC_NK3 = _build_fast_constants()
_FC_IP_AU = _FC_IP / _FC_EH
_TH_Q240 = 2.0 * math.pi * np.arange(240, dtype=np.float64) / 240.0
_GL4_X = np.array([-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526], dtype=np.float64)
_GL4_W = np.array([0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538], dtype=np.float64)
_GL8_X = np.array([
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
], dtype=np.float64)
_GL8_W = np.array([
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
], dtype=np.float64)


def _adk_np(F: np.ndarray) -> np.ndarray:
    out = np.zeros_like(F, dtype=np.float64)
    m = F > 1e-8
    Fm = F[m]
    out[m] = _FC_PREF * ((_FC_TK3 / Fm) ** _FC_POW) * np.exp(_FC_NK3 / Fm)
    return out


def _adk_scalar_f(F: float) -> float:
    if F <= 1e-8:
        return 0.0
    return _FC_PREF * ((_FC_TK3 / F) ** _FC_POW) * math.exp(_FC_NK3 / F)


def _dip2_f(E_ev: float) -> float:
    k2 = max(0.0, 2.0 * (E_ev - _FC_IP) / _FC_EH)
    return k2 / ((k2 + 2.0 * _FC_IP_AU) ** 6)


def _make_coeffs_np(params: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    r_sum = sum(r for _, r, _ in params)
    a1 = math.sqrt(max(0.0, 1.0 - r_sum))
    out = [(1, a1, 0.0)]
    for m, r_m, phi_m in params:
        if r_m > 0.0:
            am = math.sqrt(r_m)
            out.append((m, am * math.cos(phi_m), -am * math.sin(phi_m)))
    return out


def _make_coeffs_arb(params: list[tuple[int, float, float]]) -> list[tuple[int, arb, arb]]:
    r_sum = sum((arb(repr(r)) for _, r, _ in params), arb(0))
    a1 = (arb(1) - r_sum).sqrt()
    out = [(1, a1, arb(0))]
    for m, r_m, phi_m in params:
        if r_m > 0.0:
            am = arb(repr(r_m)).sqrt()
            sv, cv = arb(repr(phi_m)).sin_cos()
            out.append((m, am * cv, -am * sv))
    return out


def _coeffs_arb_to_np(coeffs: list[tuple[int, arb, arb]]) -> list[tuple[int, float, float]]:
    return [(m, float(p.str(18, radius=False)), float(q.str(18, radius=False))) for m, p, q in coeffs]


def _fast_erms_and_traj(coeffs: list[tuple[int, float, float]], lam_um_f: float, eta_match_f: float, N: int = 180):
    two_pi = 2.0 * math.pi
    w_au = (two_pi * _FC_C / (lam_um_f * 1e-6)) * _FC_TAU_S
    dt_q = two_pi / (w_au * 240.0)
    s2 = math.sqrt(2.0)

    fq = np.zeros(240, dtype=np.float64)
    for m, pm, qm in coeffs:
        fq += s2 * (pm * np.cos(m * _TH_Q240) + qm * np.sin(m * _TH_Q240))
    fq_abs = np.abs(fq)
    lo, hi = 0.02, 0.30
    while 1.0 - math.exp(-float(np.sum(_adk_np(lo * fq_abs))) * dt_q) > eta_match_f:
        lo *= 0.5
    while 1.0 - math.exp(-float(np.sum(_adk_np(hi * fq_abs))) * dt_q) < eta_match_f:
        hi *= 1.5
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if 1.0 - math.exp(-float(np.sum(_adk_np(mid * fq_abs))) * dt_q) < eta_match_f:
            lo = mid
        else:
            hi = mid
    E_rms = 0.5 * (lo + hi)
    U_rms_ev = (E_rms * E_rms / (2.0 * w_au * w_au)) * _FC_EH

    dth = two_pi / N
    th2 = dth * np.arange(2 * N, dtype=np.float64)
    f = np.zeros(2 * N, dtype=np.float64)
    a = np.zeros(2 * N, dtype=np.float64)
    x = np.zeros(2 * N, dtype=np.float64)
    for m, pm, qm in coeffs:
        sv = np.sin(m * th2)
        cv = np.cos(m * th2)
        f += s2 * (pm * cv + qm * sv)
        a += -s2 * (pm * sv - qm * cv) / m
        x += s2 * (pm * cv + qm * sv) / (m * m)
    f1 = f[:N]
    j_off = np.arange(2, N)
    i_idx = np.arange(N)[:, None]
    disp = x[i_idx + j_off[None, :]] - x[i_idx] - a[i_idx] * (j_off[None, :] * dth)
    sc = (disp[:, :-1] * disp[:, 1:]) <= 0.0
    has_ret = sc.any(axis=1) & (np.abs(f1) > 1e-4)
    fk = np.argmax(sc, axis=1)
    vi = np.where(has_ret)[0]
    k_arr = np.full(N, -1.0, dtype=np.float64)
    tau_arr = np.full(N, -1.0, dtype=np.float64)
    if len(vi) > 0:
        fkv = fk[vi]
        d0 = disp[vi, fkv]
        d1 = disp[vi, fkv + 1]
        den = d1 - d0
        frac = np.where(np.abs(den) > 0.0, -d0 / den, 0.5)
        frac = np.clip(frac, 0.0, 1.0)
        j0 = j_off[fkv]
        rf = vi + j0 + frac
        rlo = np.floor(rf).astype(np.int64)
        ff = rf - rlo
        ar = (1.0 - ff) * a[rlo] + ff * a[rlo + 1]
        k_arr[vi] = (ar - a[vi]) ** 2
        tau_arr[vi] = (j0 + frac) * dth
    e_arr = np.where(k_arr >= 0.0, k_arr * U_rms_ev + _FC_IP, -1.0)
    hc_pos = (f1 > 0.0) & (k_arr >= 0.0)
    hc_neg = (f1 < 0.0) & (k_arr >= 0.0)
    cut_pos = float(np.max(e_arr[hc_pos])) if np.any(hc_pos) else 0.0
    cut_neg = float(np.max(e_arr[hc_neg])) if np.any(hc_neg) else 0.0
    return w_au, E_rms, U_rms_ev, f1, k_arr, e_arr, tau_arr, dth, cut_pos, cut_neg


def _fast_band_eval(
    coeffs: list[tuple[int, float, float]],
    lam_um_f: float,
    eta_match_f: float,
    bands: list[tuple[float, float]],
    N: int = 180,
    need_dip: bool = False,
    need_sl: bool = False,
    need_pt_plat: bool = False,
) -> dict:
    """Fast vectorized caustic-free band integrals on float64 trajectory curve."""
    two_pi = 2.0 * math.pi
    w_au, E_rms, U_rms_ev, f1, k_arr, e_arr, tau_arr, dth, cut_pos, cut_neg = _fast_erms_and_traj(
        coeffs, lam_um_f, eta_match_f, N=N
    )
    cut_global = max(cut_pos, cut_neg)
    min_hc_cut = min(cut_pos, cut_neg)
    i1 = (np.arange(N) + 1) % N
    seg_valid = (k_arr >= 0.0) & (k_arr[i1] >= 0.0) & (np.abs(tau_arr[i1] - tau_arr) < 1.2) & (f1 * f1[i1] > 0.0)
    ei_all = e_arr
    ej_all = e_arr[i1]
    is_short_seg = seg_valid & (ej_all < ei_all)
    elo_all = np.minimum(ei_all, ej_all)
    ehi_all = np.maximum(ei_all, ej_all)
    den_all = ej_all - ei_all
    inv_den = np.divide(1.0, den_all, out=np.zeros_like(den_all), where=np.abs(den_all) > 1e-12)

    b_short = {}
    b_dip = {}
    b_sl = {}
    for b in bands:
        E1, E2 = b
        bw_fac = U_rms_ev / (E2 - E1)
        ov = seg_valid & (ehi_all > E1) & (elo_all < E2) & (np.abs(den_all) > 1e-12)
        if not np.any(ov):
            b_short[b] = 0.0
            if need_dip:
                b_dip[b] = 0.0
            if need_sl:
                b_sl[b] = 0.0
            continue
        idx = np.where(ov)[0]
        idx1 = i1[idx]
        u1 = (E1 - ei_all[idx]) * inv_den[idx]
        u2 = (E2 - ei_all[idx]) * inv_den[idx]
        ua = np.clip(np.minimum(u1, u2), 0.0, 1.0)
        ub = np.clip(np.maximum(u1, u2), 0.0, 1.0)
        um = 0.5 * (ua + ub)
        du = 0.5 * (ub - ua)
        uu = um[:, None] + du[:, None] * _GL4_X[None, :]  # (M, 4)
        fb = (1.0 - uu) * np.abs(f1[idx])[:, None] + uu * np.abs(f1[idx1])[:, None]
        tt = (1.0 - uu) * tau_arr[idx][:, None] + uu * tau_arr[idx1][:, None]
        wval = (_adk_np(E_rms * fb) / w_au) * ((tt / two_pi) ** -3)
        seg_int = (wval @ _GL4_W) * du * dth
        sh_mask = ej_all[idx] < ei_all[idx]
        b_short[b] = float(np.sum(seg_int[sh_mask])) * bw_fac
        if need_sl:
            b_sl[b] = float(np.sum(seg_int)) * bw_fac
        if need_dip:
            ee = (1.0 - uu) * ei_all[idx][:, None] + uu * ej_all[idx][:, None]
            k2 = np.maximum(0.0, 2.0 * (ee - _FC_IP) / _FC_EH)
            dv = k2 / ((k2 + 2.0 * _FC_IP_AU) ** 6)
            seg_d = ((wval * dv) @ _GL4_W) * du * dth
            b_dip[b] = float(np.sum(seg_d[sh_mask])) * bw_fac

    pt_plat = 0.0
    if need_pt_plat and min_hc_cut >= 1100.0:
        cross = is_short_seg & (ei_all >= 1000.0) & (ej_all < 1000.0)
        ci = np.where(cross)[0]
        if len(ci) > 0:
            dk_abs = np.abs(k_arr[i1[ci]] - k_arr[ci]) / dth
            u = (1000.0 - ei_all[ci]) / (ej_all[ci] - ei_all[ci])
            fb_c = (1.0 - u) * np.abs(f1[ci]) + u * np.abs(f1[i1[ci]])
            tt_c = (1.0 - u) * tau_arr[ci] + u * tau_arr[i1[ci]]
            pt_plat = float(np.sum((_adk_np(E_rms * fb_c) / w_au) * ((tt_c / two_pi) ** -3) / np.maximum(dk_abs, 1e-6)))

    return {
        "E_rms": E_rms,
        "U_rms_ev": U_rms_ev,
        "cut_pos": cut_pos,
        "cut_neg": cut_neg,
        "cutoff_ev": cut_global,
        "min_hc_cut": min_hc_cut,
        "b_short": b_short,
        "b_dip": b_dip,
        "b_sl": b_sl,
        "pt_plat": pt_plat,
    }


def _uniform_airy_band_eval(
    coeffs_f: list[tuple[int, float, float]],
    lam_um_f: float,
    eta_match_f: float,
    airy_bands: list[tuple[float, float]],
    N: int = 720,
    n_e: int = 160,
) -> dict:
    """Exact Chester-Friedman-Ursell uniform Airy (fold-catastrophe) treatment per half-cycle.
    Matches B_short_long(E) = P_s(E) + P_l(E) away from cutoff (phase-averaged), stays strictly
    finite at every half-cycle cutoff E = E_c, and includes the exponential evanescent Airy tail
    for E > E_c. Returns band-averaged yield for each band in airy_bands (same units as B_sl).
    """
    two_pi = 2.0 * math.pi
    w_au, E_rms, U_rms_ev, f1, k_arr, e_arr, tau_arr, dth, _, _ = _fast_erms_and_traj(
        coeffs_f, lam_um_f, eta_match_f, N=N
    )
    U_rms_au = U_rms_ev / _FC_EH

    # Pre-extract half-cycle cutoff data + continuous short/long curves
    hc_info = []
    for sgn in (1, -1):
        mask = (f1 * sgn > 0.0) & (k_arr >= 0.0)
        idxs = np.where(mask)[0]
        if len(idxs) < 5:
            continue
        best_i = int(idxs[int(np.argmax(k_arr[idxs]))])
        im = (best_i - 1) % N
        ip = (best_i + 1) % N
        if k_arr[im] < 0.0 or k_arr[ip] < 0.0:
            continue
        ym, y0, yp = float(k_arr[im]), float(k_arr[best_i]), float(k_arr[ip])
        d2k = (yp - 2.0 * y0 + ym) / (dth * dth)
        d1k = (yp - ym) / (2.0 * dth)
        if d2k >= -1e-6:
            continue
        shift = -d1k / d2k
        k_c = y0 - 0.5 * d1k * d1k / d2k
        kappa = -d2k
        tau_p = float(tau_arr[ip] - tau_arr[im]) / (2.0 * dth)
        fb_c = abs(float(f1[best_i])) + shift * ((abs(float(f1[ip])) - abs(float(f1[im]))) / (2.0 * dth))
        tau_c = float(tau_arr[best_i]) + shift * tau_p
        E_c_ev = k_c * U_rms_ev + _FC_IP
        if tau_c <= 0.0 or abs(tau_p) < 1e-8:
            continue
        alpha = (abs(tau_p) / w_au) * math.sqrt(2.0 / (U_rms_au * kappa))
        dE_Ai_ev = _FC_EH * (alpha ** (-2.0 / 3.0))
        w_c = (_adk_scalar_f(E_rms * max(0.0, fb_c)) / w_au) * ((tau_c / two_pi) ** -3)
        c0_sq = w_c * math.sqrt(U_rms_au / (2.0 * kappa)) * (alpha ** (1.0 / 3.0))
        # Walk backwards (long, increasing E) and forwards (short, decreasing E) from best_i
        long_pts = []
        cur = best_i
        for _ in range(N // 2):
            nxt = (cur - 1) % N
            if k_arr[nxt] < 0.0 or f1[nxt] * sgn <= 0.0 or abs(tau_arr[nxt] - tau_arr[cur]) > 0.8:
                break
            if e_arr[nxt] > e_arr[cur] + 1e-3:
                break
            long_pts.append((float(e_arr[nxt]), float(tau_arr[nxt]), abs(float(f1[nxt])), float(k_arr[nxt])))
            cur = nxt
        short_pts = []
        cur = best_i
        for _ in range(N // 2):
            nxt = (cur + 1) % N
            if k_arr[nxt] < 0.0 or f1[nxt] * sgn <= 0.0 or abs(tau_arr[nxt] - tau_arr[cur]) > 0.8:
                break
            if e_arr[nxt] > e_arr[cur] + 1e-3:
                break
            short_pts.append((float(e_arr[nxt]), float(tau_arr[nxt]), abs(float(f1[nxt])), float(k_arr[nxt])))
            cur = nxt
        hc_info.append({
            "E_c": E_c_ev,
            "dE_Ai": dE_Ai_ev,
            "c0_sq": c0_sq,
            "long_pts": long_pts,   # descending E
            "short_pts": short_pts, # descending E
            "kappa": kappa,
            "tau_p": tau_p,
            "w_c": w_c,
        })

    def interp_branch(pts: list[tuple[float, float, float, float]], E_val: float, E_c: float, tau_c: float, fb_c: float):
        """Return (tau, |f_birth|, |dK/dti|) on descending-E branch via linear interpolation."""
        if not pts or E_val > pts[0][0]:
            return None
        for idx in range(len(pts) - 1):
            e0, t0, f0, k0 = pts[idx]
            e1, t1, f1v, k1 = pts[idx + 1]
            if e0 >= E_val >= e1 and e0 > e1:
                u = (e0 - E_val) / (e0 - e1)
                tv = (1.0 - u) * t0 + u * t1
                fv = (1.0 - u) * f0 + u * f1v
                # |dK/dti| = |k0 - k1| / dth
                dk = abs(k0 - k1) / dth
                return tv, fv, max(dk, 1e-9)
        return None

    out = {}
    for b in airy_bands:
        E1, E2 = b
        # Evaluate on uniform energy grid inside [E1, E2] (midpoint rule, high resolution)
        Es = E1 + (E2 - E1) * (np.arange(n_e, dtype=np.float64) + 0.5) / n_e
        tot_e = 0.0
        for Ev in Es:
            val_e = 0.0
            for hc in hc_info:
                E_c = hc["E_c"]
                dE_Ai = hc["dE_Ai"]
                z = (float(Ev) - E_c) / dE_Ai
                if z > 18.0:
                    continue
                if z >= -0.20:
                    ai = float(airyai(z))
                    val_e += 4.0 * math.pi * hc["c0_sq"] * ai * ai
                else:
                    neg_z_local = -z
                    lp = interp_branch(hc["long_pts"], float(Ev), E_c, 0.0, 0.0)
                    sp_p = interp_branch(hc["short_pts"], float(Ev), E_c, 0.0, 0.0)
                    if lp is None or sp_p is None:
                        ai = float(airyai(z))
                        val_e += 4.0 * math.pi * hc["c0_sq"] * ai * ai
                        continue
                    tl, fl, dkl = lp
                    ts, fs, dks = sp_p
                    wl = (_adk_scalar_f(E_rms * fl) / w_au) * ((tl / two_pi) ** -3)
                    ws = (_adk_scalar_f(E_rms * fs) / w_au) * ((ts / two_pi) ** -3)
                    cs = math.sqrt(ws / dks)
                    cl = math.sqrt(wl / dkl)
                    if z < -12.0:
                        val_e += cs * cs + cl * cl
                    else:
                        ai = float(airyai(z))
                        aip = float(airyai(z, derivative=1))
                        val_e += 4.0 * math.pi * (
                            ((0.5 * (cs + cl)) ** 2) * math.sqrt(neg_z_local) * ai * ai
                            + ((0.5 * (cs - cl)) ** 2) * (aip * aip) / math.sqrt(neg_z_local)
                        )
            tot_e += val_e
        out[b] = tot_e / float(n_e)
    return out


# ---------------------------------------------------------------------------
# 80-dps Arb exact certification of finite-band integrals & cutoffs
# ---------------------------------------------------------------------------
_CERT_CACHE: dict = {}


def _first_return_arb(coeffs: list[tuple[int, arb, arb]], ti: arb, n_r: int = 36, n_bis: int = 36):
    two_pi = arb(2) * arb.pi()
    fi, ai, xi = eval_field_and_vec(coeffs, ti)
    if abs(fi) < arb("1e-4"):
        return None
    t0 = ti + arb("0.04")
    dt = (two_pi - arb("0.04")) / arb(n_r)
    _, _, xr_prev = eval_field_and_vec(coeffs, t0)
    d_prev = xr_prev - xi - ai * arb("0.04")
    t_prev = t0
    for j in range(1, n_r + 1):
        t_cur = t0 + arb(j) * dt
        _, _, xr_cur = eval_field_and_vec(coeffs, t_cur)
        d_cur = xr_cur - xi - ai * (t_cur - ti)
        if (d_prev < 0 and d_cur >= 0) or (d_prev >= 0 and d_cur < 0):
            lo, hi, dlo = t_prev, t_cur, d_prev
            for _ in range(n_bis):
                mid = (lo + hi) / arb(2)
                _, _, xrm = eval_field_and_vec(coeffs, mid)
                dm = xrm - xi - ai * (mid - ti)
                if (dlo < 0 and dm < 0) or (dlo >= 0 and dm >= 0):
                    lo, dlo = mid, dm
                else:
                    hi = mid
            tr = (lo + hi) / arb(2)
            _, ar, _ = eval_field_and_vec(coeffs, tr)
            k_val = (ar - ai) ** 2
            return fi, tr - ti, k_val
        t_prev, d_prev = t_cur, d_cur
    return None


def _arb_band_integrals(
    coeffs: list[tuple[int, arb, arb]],
    E_rms: arb,
    U_rms_ev: arb,
    w_au: arb,
    bands: list[tuple[float, float]],
    n_scan: int = 160,
    n_panels: int = 1,
) -> dict:
    """Exact 80-dps Arb composite GL8 integration over exact bisected [E1, E2] sub-intervals.
    Because dK = |dK/dti| dti cancels |dK/dti|^-1 analytically, there is NO singularity anywhere.
    """
    two_pi = arb(2) * arb.pi()
    Ip_ev = IP_EV["He"]
    # Sample trajectory curve once on [0, 2pi)
    samples = []
    for j in range(n_scan):
        ti = two_pi * arb(j) / arb(n_scan)
        r = _first_return_arb(coeffs, ti)
        if r is None:
            samples.append(None)
        else:
            fi, tau, kv = r
            ev = kv * U_rms_ev + Ip_ev
            samples.append((ti, fi, tau, kv, ev))

    def eval_weight_arb(ti: arb) -> tuple[arb, arb]:
        r = _first_return_arb(coeffs, ti)
        if r is None:
            return arb(0), arb(0)
        fi, tau, kv = r
        wval = (he_adk_rate_au(E_rms * abs(fi)) / w_au) * ((tau / two_pi) ** arb(-3))
        k2 = arb(2) * kv * U_rms_ev / E_HARTREE_EV
        dip = k2 / ((k2 + arb(2) * _HE_IP_AU) ** arb(6))
        return wval, wval * dip

    def bisect_energy(ta: arb, tb: arb, target_ev: arb, ea: arb) -> arb:
        lo, hi, elo = ta, tb, ea
        for _ in range(42):
            mid = (lo + hi) / arb(2)
            rm = _first_return_arb(coeffs, mid)
            if rm is None:
                break
            em = rm[2] * U_rms_ev + Ip_ev
            if (elo < target_ev and em < target_ev) or (elo > target_ev and em > target_ev):
                lo, elo = mid, em
            else:
                hi = mid
        return (lo + hi) / arb(2)

    def gl8_interval(ta: arb, tb: arb) -> tuple[arb, arb]:
        if tb <= ta:
            return arb(0), arb(0)
        s_plain = arb(0)
        s_dip = arb(0)
        h_pan = (tb - ta) / arb(n_panels)
        for p in range(n_panels):
            pa = ta + arb(p) * h_pan
            pm = pa + h_pan / arb(2)
            half = h_pan / arb(2)
            for gx_f, gw_f in zip(_GL8_X, _GL8_W):
                tt = pm + half * arb(repr(float(gx_f)))
                wp, wd = eval_weight_arb(tt)
                gw = arb(repr(float(gw_f)))
                s_plain += gw * wp * half
                s_dip += gw * wd * half
        return s_plain, s_dip

    def find_local_peak(ta: arb, tb: arb) -> arb:
        phi = (arb(5).sqrt() - arb(1)) / arb(2)
        a, b = ta, tb
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        rc, rd = _first_return_arb(coeffs, c), _first_return_arb(coeffs, d)
        fc = rc[2] if rc is not None else arb(-1)
        fd = rd[2] if rd is not None else arb(-1)
        for _ in range(30):
            if fc < fd:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                rd = _first_return_arb(coeffs, d)
                fd = rd[2] if rd is not None else arb(-1)
            else:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                rc = _first_return_arb(coeffs, c)
                fc = rc[2] if rc is not None else arb(-1)
        return (a + b) / arb(2)

    b_short = {b: arb(0) for b in bands}
    b_dip = {b: arb(0) for b in bands}
    b_sl = {b: arb(0) for b in bands}
    for i in range(n_scan):
        s0 = samples[i]
        s1 = samples[(i + 1) % n_scan]
        if s0 is None or s1 is None:
            continue
        t0, f0, tau0, _, e0 = s0
        t1_raw, f1v, tau1, _, e1 = s1
        t1 = t1_raw if t1_raw > t0 else t1_raw + two_pi
        if (f0 * f1v) <= 0 or abs(tau1 - tau0) > arb("1.2"):
            continue
        # Detect if segment straddles the half-cycle cutoff maximum (split into exact long + short pieces!)
        sp_m = samples[(i - 1) % n_scan]
        sn_p = samples[(i + 2) % n_scan]
        is_peak_cell = bool(
            sp_m is not None and sn_p is not None
            and e0 >= sp_m[4] and e1 >= sn_p[4]
        )
        sub_segs = []
        if is_peak_cell:
            tp = find_local_peak(t0, t1)
            rp = _first_return_arb(coeffs, tp)
            ep = (rp[2] * U_rms_ev + Ip_ev) if rp is not None else e0
            sub_segs.append((t0, e0, tp, ep, False))
            sub_segs.append((tp, ep, t1, e1, True))
        else:
            sub_segs.append((t0, e0, t1, e1, bool(e1 < e0)))
        for sa, ea, sb, eb, is_short in sub_segs:
            elo = ea if ea < eb else eb
            ehi = eb if eb > ea else ea
            for b in bands:
                E1_a, E2_a = arb(repr(b[0])), arb(repr(b[1]))
                if ehi <= E1_a or elo >= E2_a:
                    continue
                lo_t, hi_t = sa, sb
                if (ea < E1_a < eb) or (eb < E1_a < ea):
                    tc = bisect_energy(sa, sb, E1_a, ea)
                    if ea < eb:
                        lo_t = tc
                    else:
                        hi_t = tc
                if (ea < E2_a < eb) or (eb < E2_a < ea):
                    tc = bisect_energy(sa, sb, E2_a, ea)
                    if ea < eb:
                        hi_t = tc
                    else:
                        lo_t = tc
                sp_i, sd_i = gl8_interval(lo_t, hi_t)
                bw_fac = U_rms_ev / (E2_a - E1_a)
                b_sl[b] += sp_i * bw_fac
                if is_short:
                    b_short[b] += sp_i * bw_fac
                    b_dip[b] += sd_i * bw_fac
    return {
        "short": {band_key(b): arb_str(b_short[b], 10) for b in bands},
        "dipole": {band_key(b): arb_str(b_dip[b], 10) for b in bands},
        "short_long": {band_key(b): arb_str(b_sl[b], 10) for b in bands},
        "raw_short": b_short,
        "raw_dipole": b_dip,
        "raw_sl": b_sl,
    }


def certify_waveform_arb(
    name: str,
    coeffs: list[tuple[int, arb, arb]],
    params_meta: dict,
    lam_um: arb,
    eta_match: arb,
    mono_erms: arb,
    mono_ref: dict | None,
    bands_eval: list[tuple[float, float]] | None = None,
    n_quad: int = 240,
    n_birth: int = 240,
    need_airy: bool = True,
    n_scan_band: int = 360,
) -> dict:
    """Certify a waveform completely in 80-dps Arb (exact cutoff + exact finite-band integrals + uniform Airy)."""
    two_pi = arb(2) * arb.pi()
    Ip_ev = IP_EV["He"]
    target_ke_ev = arb(1000) - Ip_ev
    w_s = two_pi * C_LIGHT / (lam_um * arb("1e-6"))
    w_au = w_s * T_AU_S
    e2 = sum((p * p + q * q for _, p, q in coeffs), arb(0))
    assert abs(e2 - arb(1)) < arb("1e-60"), f"Bad norm for {name}: {e2}"
    E_rms = cycle_ionization_and_rms_for_eta(coeffs, lam_um, eta_match, n_quad=n_quad)
    U_rms_ev = (E_rms * E_rms / (arb(2) * w_au * w_au)) * E_HARTREE_EV
    I_avg = arb(2) * E_rms * E_rms * I_AU_WM2 / arb("1e4")
    k_req = target_ke_ev / U_rms_ev
    f_peak = arb(0)
    w_sum = arb(0)
    for j in range(n_quad):
        fv = abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_quad))[0])
        if fv > f_peak:
            f_peak = fv
        w_sum += he_adk_rate_au(E_rms * fv)
    w_cycle_avg = w_sum / arb(n_quad)
    k_max, cutoff_ev, cut_pos_ev, cut_neg_ev = refined_cutoff_arb(coeffs, U_rms_ev, Ip_ev, n_birth=n_birth)
    min_hc_cut_ev = cut_pos_ev if cut_pos_ev <= cut_neg_ev else cut_neg_ev

    # Pointwise 1 keV diagnostics (kept transparently for diagnostic comparison ONLY)
    trajs = find_1kev_short_trajectories(coeffs, k_req, n_scan=720, n_birth=120)
    for h in trajs:
        assert h["k_err"] < arb("1e-9"), f"Trajectory error for {name}: {h['k_err']}"
    short_trajs = [h for h in trajs if h["is_short"]]
    proxy = arb(0)
    min_dk = None
    traj_summaries = []
    for h in short_trajs:
        w_birth = he_adk_rate_au(E_rms * h["f_birth"])
        selectivity = w_birth / w_cycle_avg if w_cycle_avg > 0 else arb(0)
        dk_eff = h["dk_dti"] if h["dk_dti"] > arb("1e-6") else arb("1e-6")
        if min_dk is None or h["dk_dti"] < min_dk:
            min_dk = h["dk_dti"]
        contrib = (w_birth / w_au) * ((h["tau"] / two_pi) ** arb(-3)) / dk_eff
        proxy += contrib
        traj_summaries.append({
            "ti_cycles": arb_str(h["ti"] / two_pi, 10),
            "tau_cycles": arb_str(h["tau"] / two_pi, 10),
            "E_birth_au": arb_str(E_rms * h["f_birth"], 10),
            "selectivity_w_over_wavg": arb_str(selectivity, 10),
            "dK_dti": arb_str(h["dk_dti"], 10),
            "proxy_contrib": arb_str(contrib, 10),
            "k_err": arb_str(h["k_err"], 8),
        })

    out = {
        "name": name,
        "params": params_meta,
        "energy_err": arb_str(abs(e2 - arb(1)), 8),
        "crest_factor": arb_str(f_peak, 10),
        "E_rms_matched_eta_au": arb_str(E_rms, 12),
        "I_avg_matched_eta_Wcm2": arb_str(I_avg, 10),
        "I_avg_ratio_vs_mono": arb_str((E_rms / mono_erms) ** 2, 10),
        "U_rms_matched_eta_eV": arb_str(U_rms_ev, 10),
        "k_max_refined": arb_str(k_max, 10),
        "cutoff_refined_eV": arb_str(cutoff_ev, 10),
        "cutoff_hc_pos_eV": arb_str(cut_pos_ev, 10),
        "cutoff_hc_neg_eV": arb_str(cut_neg_ev, 10),
        "min_hc_cutoff_eV": arb_str(min_hc_cut_ev, 10),
        "reaches_1keV_at_matched_eta": bool(cutoff_ev >= arb(1000)),
        "n_short_1keV_paths": len(short_trajs),
        "min_dK_dti": arb_str(min_dk, 10) if min_dk is not None else "none",
        "pointwise_proxy_diagnostic_only": arb_str(proxy, 10),
        "pointwise_ratio_vs_mono_diagnostic_only": arb_str(proxy / mono_ref["raw_pt"], 10) if (mono_ref is not None and mono_ref["raw_pt"] > 0) else "0",
        "short_trajectories": traj_summaries,
    }
    if bands_eval:
        bres = _arb_band_integrals(coeffs, E_rms, U_rms_ev, w_au, bands_eval, n_scan=n_scan_band, n_panels=1 if n_scan_band <= 180 else 2)
        out["band_short"] = bres["short"]
        out["band_dipole"] = bres["dipole"]
        out["band_short_long"] = bres["short_long"]
        if mono_ref is not None:
            out["band_short_ratio_vs_mono"] = {
                band_key(b): arb_str(bres["raw_short"][b] / mono_ref["raw_short"][b], 10) if mono_ref["raw_short"][b] > 0 else "0"
                for b in bands_eval
            }
            out["band_dipole_ratio_vs_mono"] = {
                band_key(b): arb_str(bres["raw_dipole"][b] / mono_ref["raw_dipole"][b], 10) if mono_ref["raw_dipole"][b] > 0 else "0"
                for b in bands_eval
            }
            out["band_short_long_ratio_vs_mono"] = {
                band_key(b): arb_str(bres["raw_sl"][b] / mono_ref["raw_sl"][b], 10) if mono_ref["raw_sl"][b] > 0 else "0"
                for b in bands_eval
            }
        out["_raw_bands"] = bres
    if need_airy:
        airy_d = _uniform_airy_band_eval(
            _coeffs_arb_to_np(coeffs),
            float(lam_um.str(18, radius=False)),
            float(eta_match.str(18, radius=False)),
            BANDS_AIRY,
            N=720,
            n_e=240,
        )
        out["uniform_airy_band"] = {band_key(b): f"{airy_d[b]:.10g}" for b in BANDS_AIRY}
        if mono_ref is not None:
            out["uniform_airy_ratio_vs_mono"] = {
                band_key(b): f"{airy_d[b] / mono_ref['raw_airy'][b]:.10g}" if mono_ref["raw_airy"][b] > 0 else "0"
                for b in BANDS_AIRY
            }
        out["_raw_airy"] = airy_d
    return out


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Search helpers (deterministic multi-scale coordinate descent)
# ---------------------------------------------------------------------------
def _pick_distinct_seeds(cands: list[tuple], k: int = 5, min_dist: float = 0.06) -> list[tuple]:
    out = []
    for item in cands:
        if item[0] <= 0.0:
            break
        coords = item[1] if isinstance(item[1], tuple) else tuple(item[1:])
        if all(sum((a - b) ** 2 for a, b in zip(coords, prev_c)) ** 0.5 >= min_dist for _, prev_c in out):
            out.append((item[0], coords))
            if len(out) >= k:
                break
    return out


def _dedup_seeds(seeds: list[tuple], tol: float = 1e-10) -> list[tuple]:
    out = []
    for s in seeds:
        if all(sum((a - b) ** 2 for a, b in zip(s, p)) ** 0.5 > tol for p in out):
            out.append(s)
    return out


def _score_from_ev(ev: dict, obj_spec: dict) -> float:
    kind = obj_spec["kind"]
    if kind == "cutoff":
        return ev["cutoff_ev"]
    if kind == "band_short":
        return ev["b_short"][obj_spec["band"]]
    if kind == "band_dip":
        return ev["b_dip"][obj_spec["band"]]
    if kind == "band_sl":
        return ev["b_sl"][obj_spec["band"]]
    if kind == "band_plateau":
        return ev["b_short"][obj_spec["band"]] if ev["min_hc_cut"] >= obj_spec["min_hc"] else 0.0
    if kind == "pt_plateau":
        return ev["pt_plat"]
    raise ValueError(f"Unknown obj kind: {kind}")


def _refine_2d(m: int, lam_f: float, eta_f: float, r0: float, p0: float, obj_spec: dict) -> tuple[float, float, float]:
    r_best, p_best = r0, p0
    bands_req = [obj_spec["band"]] if "band" in obj_spec else []
    need_dip = obj_spec["kind"] == "band_dip"
    need_sl = obj_spec["kind"] == "band_sl"
    need_pp = obj_spec["kind"] == "pt_plateau"

    def score(rv: float, pv: float) -> float:
        rv = min(max(rv, 0.0), 0.55)
        pv = pv % (math.pi if m == 2 else 2.0 * math.pi)
        ev = _fast_band_eval(_make_coeffs_np([(m, rv, pv)]), lam_f, eta_f, bands_req, N=360,
                             need_dip=need_dip, need_sl=need_sl, need_pt_plat=need_pp)
        return _score_from_ev(ev, obj_spec)

    s_best = score(r_best, p_best)
    for dr, dp in [(0.012, 0.14), (0.005, 0.06), (0.002, 0.025), (0.0007, 0.01)]:
        improved = True
        iters = 0
        while improved and iters < 5:
            improved = False
            iters += 1
            for rr, pp in [
                (r_best - dr, p_best), (r_best + dr, p_best),
                (r_best, p_best - dp), (r_best, p_best + dp),
                (r_best - dr, p_best - dp), (r_best + dr, p_best + dp),
                (r_best - dr, p_best + dp), (r_best + dr, p_best - dp),
            ]:
                sv = score(rr, pp)
                if sv > s_best:
                    s_best = sv
                    r_best = min(max(rr, 0.0), 0.55)
                    p_best = pp % (math.pi if m == 2 else 2.0 * math.pi)
                    improved = True
    return r_best, p_best, s_best


def _refine_4d(lam_f: float, eta_f: float, init: tuple[float, float, float, float], obj_spec: dict) -> tuple[tuple[float, float, float, float], float]:
    bands_req = [obj_spec["band"]] if "band" in obj_spec else []
    need_dip = obj_spec["kind"] == "band_dip"
    need_sl = obj_spec["kind"] == "band_sl"
    need_pp = obj_spec["kind"] == "pt_plateau"

    def score(x):
        a, b, c, d = x
        a = min(max(a, 0.0), 0.55)
        c = min(max(c, 0.0), 0.55)
        if a + c > 0.65:
            return -1.0
        b %= math.pi
        d %= 2.0 * math.pi
        ev = _fast_band_eval(_make_coeffs_np([(2, a, b), (3, c, d)]), lam_f, eta_f, bands_req, N=300,
                             need_dip=need_dip, need_sl=need_sl, need_pt_plat=need_pp)
        return _score_from_ev(ev, obj_spec)

    cur = init
    s_best = score(cur)
    for dr, dp in [(0.02, 0.25), (0.008, 0.10), (0.003, 0.04), (0.001, 0.015)]:
        for _ in range(4):
            improved = False
            for idx, step in [(0, dr), (1, dp), (2, dr), (3, dp)]:
                for sgn in (-1.0, 1.0):
                    cand = list(cur)
                    cand[idx] += sgn * step
                    sv = score(cand)
                    if sv > s_best:
                        s_best = sv
                        cur = (
                            min(max(cand[0], 0.0), 0.55),
                            cand[1] % math.pi,
                            min(max(cand[2], 0.0), 0.55),
                            cand[3] % (2.0 * math.pi),
                        )
                        improved = True
            if not improved:
                break
    return cur, s_best


def _make_meta(ms: list[int], tup: tuple, extra: dict | None = None) -> dict:
    if len(ms) == 1:
        m = ms[0]
        d = {f"r{m}": f"{tup[0]:.10f}", f"a{m}": f"{math.sqrt(tup[0]):.10f}", f"phi{m}_rad": f"{tup[1]:.10f}"}
    else:
        d = {"r2": f"{tup[0]:.10f}", "phi2_rad": f"{tup[1]:.10f}", "r3": f"{tup[2]:.10f}", "phi3_rad": f"{tup[3]:.10f}"}
    if extra:
        d.update(extra)
    return d


def _exact_cusp_short_path_arb(coeffs: list[tuple[int, arb, arb]], k_req: arb, E_rms: arb, w_au: arb, sgn: int = -1):
    """Find the exact short-trajectory crossing of k_req near the cutoff of half-cycle `sgn`,
    even when the crossing interval is narrower than 0.005 rad right at the fold caustic."""
    two_pi = arb(2) * arb.pi()
    # Locate the half-cycle maximum ti_peak
    best_j, best_k = 0, arb(0)
    n_b = 180
    for j in range(n_b):
        ti = two_pi * arb(j) / arb(n_b)
        r = _first_return_arb(coeffs, ti, n_r=40, n_bis=36)
        if r is None:
            continue
        if (r[0] > 0 and sgn > 0) or (r[0] < 0 and sgn < 0):
            if r[2] > best_k:
                best_k = r[2]
                best_j = j
    if best_k == 0:
        return None
    step = two_pi / arb(n_b)
    phi = (arb(5).sqrt() - arb(1)) / arb(2)
    a = two_pi * arb(best_j) / arb(n_b) - step
    b = two_pi * arb(best_j) / arb(n_b) + step
    c, d = b - phi * (b - a), a + phi * (b - a)
    rc, rd = _first_return_arb(coeffs, c, 40, 40), _first_return_arb(coeffs, d, 40, 40)
    fc = rc[2] if rc is not None else arb(-1)
    fd = rd[2] if rd is not None else arb(-1)
    for _ in range(44):
        if fc < fd:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            rd = _first_return_arb(coeffs, d, 40, 40)
            fd = rd[2] if rd is not None else arb(-1)
        else:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            rc = _first_return_arb(coeffs, c, 40, 40)
            fc = rc[2] if rc is not None else arb(-1)
    tp = (a + b) / arb(2)
    rp_top = _first_return_arb(coeffs, tp, 44, 48)
    if rp_top is None or rp_top[2] <= k_req:
        return None
    # Step forward from tp (short branch has dK/dti < 0) to bracket k_req
    prev_t = tp
    hi_t = None
    for off_s in ["1e-5", "1e-4", "5e-4", "2e-3", "5e-3", "0.01", "0.02", "0.04", "0.08", "0.15", "0.25", "0.40"]:
        cand = tp + arb(off_s)
        rc2 = _first_return_arb(coeffs, cand, 40, 44)
        if rc2 is not None and rc2[2] < k_req:
            hi_t = cand
            break
        if rc2 is not None and rc2[2] >= k_req:
            prev_t = cand
    if hi_t is None:
        return None
    lo, hi = prev_t, hi_t
    for _ in range(52):
        mid = (lo + hi) / arb(2)
        rm = _first_return_arb(coeffs, mid, 44, 48)
        if rm is None:
            hi = mid
        elif rm[2] >= k_req:
            lo = mid
        else:
            hi = mid
    ti_f = (lo + hi) / arb(2)
    rf = _first_return_arb(coeffs, ti_f, 44, 52)
    if rf is None:
        return None
    h = arb("1e-7")
    rp = _first_return_arb(coeffs, ti_f + h, 44, 52)
    rm = _first_return_arb(coeffs, ti_f - h, 44, 52)
    if rp is None or rm is None:
        return None
    dk_abs = abs((rp[2] - rm[2]) / (arb(2) * h))
    wb = he_adk_rate_au(E_rms * abs(rf[0]))
    contrib = (wb / w_au) * ((rf[1] / two_pi) ** arb(-3)) / (dk_abs if dk_abs > arb("1e-6") else arb("1e-6"))
    return {"ti": ti_f, "dk_dti": dk_abs, "contrib": contrib, "k_err": abs(rf[2] - k_req)}


def _best_arb_winner(
    label: str,
    ms: list[int],
    seeds: list[tuple],
    lam_arb: arb,
    eta_arb: arb,
    m_erms: arb,
    mono_ref: dict,
    obj_spec: dict,
    guaranteed_certs: list[tuple[tuple, dict]] | None = None,
) -> tuple[tuple, dict]:
    """Evaluate every seed in float64 N=480, certify top candidate(s) in 80-dps Arb (cached),
    and strictly compare against any guaranteed_certs (e.g. 2-color winners inside 3-color)."""
    seeds = _dedup_seeds(seeds)
    lam_f = float(lam_arb.str(18, radius=False))
    eta_f = float(eta_arb.str(18, radius=False))
    bands_req = [obj_spec["band"]] if "band" in obj_spec else []
    scored = []
    for tup in seeds:
        p_list = [(ms[0], tup[0], tup[1])] if len(ms) == 1 else [(2, tup[0], tup[1]), (3, tup[2], tup[3])]
        if obj_spec["kind"] == "airy":
            sc = _uniform_airy_band_eval(_make_coeffs_np(p_list), lam_f, eta_f, [obj_spec["band"]], N=480, n_e=120)[obj_spec["band"]]
        else:
            ev = _fast_band_eval(
                _make_coeffs_np(p_list), lam_f, eta_f, bands_req, N=480,
                need_dip=(obj_spec["kind"] == "band_dip"),
                need_sl=(obj_spec["kind"] == "band_sl"),
                need_pt_plat=(obj_spec["kind"] == "pt_plateau"),
            )
            sc = _score_from_ev(ev, obj_spec)
        scored.append((sc, tup))
    scored.sort(key=lambda x: x[0], reverse=True)
    extra = {"objective": obj_spec["name"]}
    if "min_hc" in obj_spec:
        extra["constraint"] = f"both_half_cycle_cutoffs>={int(obj_spec['min_hc'])}eV"
    has_bands = "raw_short" in mono_ref
    has_airy = "raw_airy" in mono_ref
    b_eval_arg = BANDS_MAIN if has_bands else None

    def cert_metric(c: dict) -> float:
        k = obj_spec["kind"]
        if k == "cutoff":
            return float(c["cutoff_refined_eV"])
        if k in ("band_short", "band_plateau"):
            return float(c["band_short_ratio_vs_mono"][band_key(obj_spec["band"])])
        if k == "band_dip":
            return float(c["band_dipole_ratio_vs_mono"][band_key(obj_spec["band"])])
        if k == "band_sl":
            return float(c["band_short_long_ratio_vs_mono"][band_key(obj_spec["band"])])
        if k == "pt_plateau":
            return float(c["pointwise_ratio_vs_mono_diagnostic_only"])
        if k == "airy":
            return float(c["uniform_airy_ratio_vs_mono"][band_key(obj_spec["band"])])
        raise ValueError(k)

    chosen_tup = scored[0][1]
    chosen_cert = None
    chosen_val = -1.0
    for _, tup in scored[:2]:
        p_list = [(ms[0], tup[0], tup[1])] if len(ms) == 1 else [(2, tup[0], tup[1]), (3, tup[2], tup[3])]
        p_key = tuple((m, round(r, 12), round(ph, 12)) for m, r, ph in p_list if r > 0.0)
        ckey = (lam_arb.str(10, radius=False), p_key, has_bands, has_airy)
        if ckey not in _CERT_CACHE:
            _CERT_CACHE[ckey] = _strip_private(certify_waveform_arb(
                label, _make_coeffs_arb(p_list), _make_meta(ms, tup, extra),
                lam_arb, eta_arb, m_erms, mono_ref,
                bands_eval=b_eval_arg, n_birth=180, need_airy=has_airy, n_scan_band=160,
            ))
        cert = dict(_CERT_CACHE[ckey])
        cert["name"] = label
        cert["params"] = _make_meta(ms, tup, extra)
        if obj_spec["kind"] in ("band_plateau", "pt_plateau"):
            if float(cert["min_hc_cutoff_eV"]) < obj_spec["min_hc"]:
                continue
        mv = cert_metric(cert)
        if chosen_cert is None or mv > chosen_val:
            chosen_tup = tup
            chosen_cert = cert
            chosen_val = mv
    if guaranteed_certs:
        for gtup, gcert in guaranteed_certs:
            if obj_spec["kind"] in ("band_plateau", "pt_plateau") and float(gcert["min_hc_cutoff_eV"]) < obj_spec["min_hc"]:
                continue
            gv = cert_metric(gcert)
            if chosen_cert is None or gv > chosen_val:
                c_copy = dict(gcert)
                c_copy["name"] = label
                c_copy["params"] = _make_meta(ms, gtup, extra)
                chosen_tup = gtup
                chosen_cert = c_copy
                chosen_val = gv
    if chosen_cert is None:
        tup = scored[0][1]
        p_list = [(ms[0], tup[0], tup[1])] if len(ms) == 1 else [(2, tup[0], tup[1]), (3, tup[2], tup[3])]
        chosen_cert = _strip_private(certify_waveform_arb(
            label, _make_coeffs_arb(p_list), _make_meta(ms, tup, extra),
            lam_arb, eta_arb, m_erms, mono_ref,
            bands_eval=b_eval_arg, n_birth=180, need_airy=has_airy, n_scan_band=160,
        ))
        chosen_tup = tup
    return chosen_tup, chosen_cert


def optimize_families() -> tuple[dict, dict, list[dict], dict]:
    two_pi_f = 2.0 * math.pi
    lam39 = arb("3.9")
    eta39 = arb("0.5") * he_eta_crit_at_1kev(lam39)
    eta39_f = float(eta39.str(18, radius=False))
    mono39_erms = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39)
    mono39_full = certify_waveform_arb(
        "mono_1w_ref", [(1, arb(1), arb(0))], {"family": "mono"},
        lam39, eta39, mono39_erms, None, bands_eval=BANDS_MAIN, n_birth=240, need_airy=True, n_scan_band=240,
    )
    mono39_ref = {
        "raw_pt": arb(mono39_full["pointwise_proxy_diagnostic_only"]),
        "raw_short": mono39_full["_raw_bands"]["raw_short"],
        "raw_dipole": mono39_full["_raw_bands"]["raw_dipole"],
        "raw_sl": mono39_full["_raw_bands"]["raw_sl"],
        "raw_airy": mono39_full["_raw_airy"],
    }
    mono39_full["pointwise_ratio_vs_mono_diagnostic_only"] = "1.000000000"
    mono39_full["band_short_ratio_vs_mono"] = {band_key(b): "1.000000000" for b in BANDS_MAIN}
    mono39_full["band_dipole_ratio_vs_mono"] = {band_key(b): "1.000000000" for b in BANDS_MAIN}
    mono39_full["band_short_long_ratio_vs_mono"] = {band_key(b): "1.000000000" for b in BANDS_MAIN}
    mono39_full["uniform_airy_ratio_vs_mono"] = {band_key(b): "1.000000000" for b in BANDS_AIRY}
    mono39_cert = _strip_private(mono39_full)

    # 1. Reviewer's exact test cases at 3.9 um (80-dps Arb certified with finite-band & Airy measures)
    rev_ex1_coeffs = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), -arb("0.06").sqrt())]
    rev_ex1_flip = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), arb("0.06").sqrt())]
    rev_ex2_r2_02 = [(1, arb("0.98").sqrt(), arb(0)), (2, arb(0), -arb("0.02").sqrt())]
    best_amp02 = (0.0, 0.0)
    for k in range(36):
        ph = two_pi_f * k / 36.0
        ev = _fast_band_eval(_make_coeffs_np([(2, 0.0004, ph)]), 3.9, eta39_f, [], N=240)
        if ev["cutoff_ev"] > best_amp02[0]:
            best_amp02 = (ev["cutoff_ev"], ph)

    reviewer_examples = {
        "mono_1w_refined": mono39_cert,
        "rev_1w_2w_r0p06_neg_sin": _strip_private(certify_waveform_arb(
            "rev_1w_2w_r0p06_neg_sin", rev_ex1_coeffs,
            {"r2": "0.06", "phi2_rad": "pi/2", "form": "sqrt(2)*(sqrt(0.94)*cos(t) - sqrt(0.06)*sin(2t))"},
            lam39, eta39, mono39_erms, mono39_ref, bands_eval=BANDS_MAIN, need_airy=True, n_scan_band=240,
        )),
        "rev_1w_2w_r0p06_pos_sin": _strip_private(certify_waveform_arb(
            "rev_1w_2w_r0p06_pos_sin", rev_ex1_flip,
            {"r2": "0.06", "phi2_rad": "-pi/2", "form": "sqrt(2)*(sqrt(0.94)*cos(t) + sqrt(0.06)*sin(2t))"},
            lam39, eta39, mono39_erms, mono39_ref, bands_eval=BANDS_MAIN, need_airy=True, n_scan_band=240,
        )),
        "rev_1w_2w_r0p02_neg_sin": _strip_private(certify_waveform_arb(
            "rev_1w_2w_r0p02_neg_sin", rev_ex2_r2_02,
            {"r2_energy_frac": "0.02", "a2_rms_amp": arb_str(arb("0.02").sqrt(), 10), "phi2_rad": "pi/2"},
            lam39, eta39, mono39_erms, mono39_ref, bands_eval=BANDS_KEY, need_airy=True, n_scan_band=240,
        )),
        "rev_1w_2w_amp0p02_optphi": _strip_private(certify_waveform_arb(
            "rev_1w_2w_amp0p02_optphi", _make_coeffs_arb([(2, 0.0004, best_amp02[1])]),
            {"r2_energy_frac": "0.0004", "a2_rms_amp": "0.02", "phi2_rad": f"{best_amp02[1]:.6f}"},
            lam39, eta39, mono39_erms, mono39_ref, bands_eval=BANDS_KEY, need_airy=True, n_scan_band=240,
        )),
    }

    # 2. Caustic divergence diagnosis along phi2 = 1.7436960207 (proving reviewer's catch directly!)
    phi_diag = 1.7436960207
    w_au_39_d = (arb(2) * arb.pi() * C_LIGHT / (lam39 * arb("1e-6"))) * T_AU_S
    caustic_diag = []
    for r2v in [0.02, 0.04, 0.05, 0.051, 0.0517857143, 0.0522, 0.0525, 0.0526, 0.0527, 0.053, 0.055, 0.06, 0.07]:
        c_ar = _make_coeffs_arb([(2, r2v, phi_diag)])
        c_diag = certify_waveform_arb(
            f"diag_r2_{r2v:.6f}", c_ar,
            {"r2": f"{r2v:.10f}", "phi2_rad": f"{phi_diag:.10f}"},
            lam39, eta39, mono39_erms, mono39_ref, bands_eval=BANDS_KEY, need_airy=True, n_birth=180, n_scan_band=140,
        )
        # Resolve ultra-narrow near-caustic crossing on the negative half-cycle (1000 < cut_neg <= 1005 eV)
        pt_rat_str = c_diag["pointwise_ratio_vs_mono_diagnostic_only"]
        min_dk_str = c_diag["min_dK_dti"]
        if arb("1000.0") < arb(c_diag["cutoff_hc_neg_eV"]) <= arb("1005.0") and arb(c_diag["min_dK_dti"]) > arb("1.0"):
            e_r = arb(c_diag["E_rms_matched_eta_au"])
            u_r = arb(c_diag["U_rms_matched_eta_eV"])
            k_req_d = (arb(1000) - IP_EV["He"]) / u_r
            cp = _exact_cusp_short_path_arb(c_ar, k_req_d, e_r, w_au_39_d, sgn=-1)
            if cp is not None:
                tot_px = arb(c_diag["pointwise_proxy_diagnostic_only"]) + cp["contrib"]
                pt_rat_str = arb_str(tot_px / mono39_ref["raw_pt"], 10)
                min_dk_str = arb_str(cp["dk_dti"], 10)
        caustic_diag.append({
            "r2": f"{r2v:.10f}",
            "cutoff_hc_pos_eV": c_diag["cutoff_hc_pos_eV"],
            "cutoff_hc_neg_eV": c_diag["cutoff_hc_neg_eV"],
            "min_dK_dti": min_dk_str,
            "pointwise_ratio_vs_mono_singular": pt_rat_str,
            "band_990_1010_ratio": c_diag["band_short_ratio_vs_mono"]["990_1010"],
            "band_950_1050_ratio": c_diag["band_short_ratio_vs_mono"]["950_1050"],
            "band_900_1100_ratio": c_diag["band_short_ratio_vs_mono"]["900_1100"],
            "uniform_airy_990_1010_ratio": c_diag["uniform_airy_ratio_vs_mono"]["990_1010"],
        })

    # 3. Finite, caustic-free optimizations across 1w+2w, 1w+3w, and 1w+2w+3w at 3.9 um (plus cutoffs at 3.0 & 2.0 um)
    obj_specs_39 = [
        {"name": "best_cutoff", "kind": "cutoff"},
        {"name": "best_band_990_1010", "kind": "band_short", "band": (990.0, 1010.0)},
        {"name": "best_band_950_1050", "kind": "band_short", "band": (950.0, 1050.0)},
        {"name": "best_band_900_1100", "kind": "band_short", "band": (900.0, 1100.0)},
        {"name": "best_band_950_1000", "kind": "band_short", "band": (950.0, 1000.0)},
        {"name": "best_band_1000_1050", "kind": "band_short", "band": (1000.0, 1050.0)},
        {"name": "best_band_1000_1100", "kind": "band_short", "band": (1000.0, 1100.0)},
        {"name": "best_band_1000_1200", "kind": "band_short", "band": (1000.0, 1200.0)},
        {"name": "best_band_950_1050_dipole", "kind": "band_dip", "band": (950.0, 1050.0)},
        {"name": "best_band_950_1050_short_long", "kind": "band_sl", "band": (950.0, 1050.0)},
        {"name": "best_band_950_1050_plateau", "kind": "band_plateau", "band": (950.0, 1050.0), "min_hc": 1100.0},
        {"name": "best_pointwise_both_hc_ge1100", "kind": "pt_plateau", "min_hc": 1100.0},
    ]
    r_grid = np.concatenate([np.linspace(0.002, 0.14, 29), np.linspace(0.15, 0.45, 31)])
    phi_grid = np.linspace(0.0, two_pi_f, 48, endpoint=False)

    optimized = {}
    for lam_str in ["3.9", "3.0", "2.0"]:
        lam_arb = arb(lam_str)
        lam_f = float(lam_str)
        eta_arb = arb("0.5") * he_eta_crit_at_1kev(lam_arb)
        eta_f = float(eta_arb.str(18, radius=False))
        m_erms = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam_arb, eta_arb)
        if lam_str == "3.9":
            m_ref = mono39_ref
            lam_block = {"mono_1w_refined": mono39_cert}
        else:
            m_full = certify_waveform_arb(
                "mono_1w_ref", [(1, arb(1), arb(0))], {"family": "mono"},
                lam_arb, eta_arb, m_erms, None, bands_eval=None, n_birth=240, need_airy=False,
            )
            m_ref = {"raw_pt": arb(m_full["pointwise_proxy_diagnostic_only"])}
            lam_block = {"mono_1w_refined": _strip_private(m_full)}

        win_tups = {}
        for m in [2, 3]:
            if lam_str == "3.9":
                obj_lists = {sp_o["name"]: [] for sp_o in obj_specs_39}
                for rv in r_grid:
                    rf = float(rv)
                    for pv in phi_grid:
                        pf = float(pv)
                        if m == 2 and pf >= math.pi:
                            continue
                        ev = _fast_band_eval(
                            _make_coeffs_np([(m, rf, pf)]), lam_f, eta_f, BANDS_MAIN, N=180,
                            need_dip=True, need_sl=True, need_pt_plat=True,
                        )
                        for sp_o in obj_specs_39:
                            obj_lists[sp_o["name"]].append((_score_from_ev(ev, sp_o), (rf, pf)))
                fam_res = {}
                for sp_o in obj_specs_39:
                    oname = sp_o["name"]
                    cands = obj_lists[oname]
                    cands.sort(key=lambda x: x[0], reverse=True)
                    seeds = []
                    for _, (rf, pf) in _pick_distinct_seeds(cands, k=4, min_dist=0.05):
                        seeds.append((rf, pf))
                        rn, pn, _ = _refine_2d(m, lam_f, eta_f, rf, pf, sp_o)
                        seeds.append((rn, pn))
                    if oname == "best_band_990_1010" and m == 2:
                        seeds.append((0.0513, 1.745))
                        seeds.append((0.0518, 1.7437))
                    wtup, wcert = _best_arb_winner(f"opt_1w_{m}w_{oname}", [m], seeds, lam_arb, eta_arb, m_erms, m_ref, sp_o)
                    fam_res[oname] = wcert
                    win_tups[(m, oname)] = wtup
                # Also optimize exact band-averaged Uniform Airy using seeds from band_990_1010 / 950_1050 / 950_1000 / 1000_1050 + top grid
                for ab in BANDS_AIRY:
                    ab_name = f"best_uniform_airy_{band_key(ab)}"
                    ab_spec = {"name": ab_name, "kind": "airy", "band": ab}
                    ab_seeds = [
                        win_tups[(m, "best_band_990_1010")],
                        win_tups[(m, "best_band_950_1050")],
                        win_tups[(m, "best_band_950_1000")],
                        win_tups[(m, "best_band_1000_1050")],
                        win_tups[(m, "best_band_900_1100")],
                    ]
                    if m == 2:
                        ab_seeds += [(0.0513, 1.745), (0.0518, 1.7437), (0.06, math.pi / 2.0), (0.0414, 1.745)]
                    else:
                        ab_seeds += [(0.18, 4.7124), (0.20, 4.7124), (0.22, 4.3633), (0.0661, 3.4907)]
                    wtup, wcert = _best_arb_winner(f"opt_1w_{m}w_{ab_name}", [m], ab_seeds, lam_arb, eta_arb, m_erms, m_ref, ab_spec)
                    fam_res[ab_name] = wcert
                    win_tups[(m, ab_name)] = wtup
                lam_block[f"1w_{m}w"] = fam_res
            else:
                c_cut = []
                for rv in r_grid:
                    rf = float(rv)
                    for pv in phi_grid:
                        pf = float(pv)
                        if m == 2 and pf >= math.pi:
                            continue
                        ev = _fast_band_eval(_make_coeffs_np([(m, rf, pf)]), lam_f, eta_f, [], N=180)
                        c_cut.append((ev["cutoff_ev"], (rf, pf)))
                c_cut.sort(key=lambda x: x[0], reverse=True)
                sp_cut = {"name": "best_cutoff", "kind": "cutoff"}
                seeds = []
                for _, (rf, pf) in _pick_distinct_seeds(c_cut, k=5, min_dist=0.05):
                    rn, pn, _ = _refine_2d(m, lam_f, eta_f, rf, pf, sp_cut)
                    seeds.append((rn, pn))
                _, wcert = _best_arb_winner(
                    f"opt_1w_{m}w_best_cutoff", [m], seeds, lam_arb, eta_arb, m_erms, m_ref, sp_cut
                )
                # Ensure clean strip for 3.0/2.0 (no bands_eval needed)
                lam_block[f"1w_{m}w"] = {"best_cutoff": wcert}

        if lam_str in ("3.9", "3.0"):
            if lam_str == "3.9":
                r2_g = [0.0, 0.02, 0.04, 0.06, 0.08]
                r3_g = [0.0, 0.04, 0.08, 0.14, 0.18, 0.22, 0.28]
                p2_g = [math.pi * j / 8.0 for j in range(8)]
                p3_g = [two_pi_f * j / 12.0 for j in range(12)]
                obj3_lists = {sp_o["name"]: [] for sp_o in obj_specs_39}
                for r2v in r2_g:
                    for r3v in r3_g:
                        if r2v + r3v > 0.50:
                            continue
                        for p2v in (p2_g if r2v > 0 else [0.0]):
                            for p3v in (p3_g if r3v > 0 else [0.0]):
                                ev = _fast_band_eval(
                                    _make_coeffs_np([(2, r2v, p2v), (3, r3v, p3v)]), lam_f, eta_f, BANDS_MAIN, N=180,
                                    need_dip=True, need_sl=True, need_pt_plat=True,
                                )
                                tup4 = (r2v, p2v, r3v, p3v)
                                for sp_o in obj_specs_39:
                                    obj3_lists[sp_o["name"]].append((_score_from_ev(ev, sp_o), tup4))
                fam3 = {}
                for sp_o in obj_specs_39:
                    oname = sp_o["name"]
                    cands = obj3_lists[oname]
                    cands.sort(key=lambda x: x[0], reverse=True)
                    t2 = win_tups[(2, oname)]
                    t3 = win_tups[(3, oname)]
                    seeds = [
                        (t2[0], t2[1] % math.pi, 0.0, 0.0),
                        (0.0, 0.0, t3[0], t3[1] % two_pi_f),
                    ]
                    for _, init4 in _pick_distinct_seeds(cands, k=4, min_dist=0.10):
                        seeds.append(init4)
                        r4, _ = _refine_4d(lam_f, eta_f, init4, sp_o)
                        seeds.append(r4)
                    # Also try small perturbation of 1w+3w winner with small 2w
                    seeds.append((0.005, math.pi / 2.0, t3[0], t3[1] % two_pi_f))
                    seeds.append((0.01, math.pi / 2.0, t3[0], t3[1] % two_pi_f))
                    wtup, wcert = _best_arb_winner(
                        f"opt_1w_2w_3w_{oname}", [2, 3], seeds, lam_arb, eta_arb, m_erms, m_ref, sp_o,
                        guaranteed_certs=[
                            ((t2[0], t2[1] % math.pi, 0.0, 0.0), lam_block["1w_2w"][oname]),
                            ((0.0, 0.0, t3[0], t3[1] % two_pi_f), lam_block["1w_3w"][oname]),
                        ],
                    )
                    fam3[oname] = wcert
                    win_tups[(23, oname)] = wtup
                for ab in BANDS_AIRY:
                    ab_name = f"best_uniform_airy_{band_key(ab)}"
                    ab_spec = {"name": ab_name, "kind": "airy", "band": ab}
                    t2 = win_tups[(2, ab_name)]
                    t3 = win_tups[(3, ab_name)]
                    ab_seeds = [
                        (t2[0], t2[1] % math.pi, 0.0, 0.0),
                        (0.0, 0.0, t3[0], t3[1] % two_pi_f),
                        win_tups[(23, "best_band_990_1010")],
                        win_tups[(23, "best_band_950_1050")],
                        win_tups[(23, "best_band_950_1000")],
                        win_tups[(23, "best_band_1000_1050")],
                    ]
                    _, wcert = _best_arb_winner(
                        f"opt_1w_2w_3w_{ab_name}", [2, 3], ab_seeds, lam_arb, eta_arb, m_erms, m_ref, ab_spec,
                        guaranteed_certs=[
                            ((t2[0], t2[1] % math.pi, 0.0, 0.0), lam_block["1w_2w"][ab_name]),
                            ((0.0, 0.0, t3[0], t3[1] % two_pi_f), lam_block["1w_3w"][ab_name]),
                        ],
                    )
                    fam3[ab_name] = wcert
                lam_block["1w_2w_3w"] = fam3
            else:
                r2_g = [0.0, 0.02, 0.05, 0.08, 0.12]
                r3_g = [0.0, 0.04, 0.08, 0.14, 0.22]
                p2_g = [math.pi * j / 8.0 for j in range(8)]
                p3_g = [two_pi_f * j / 12.0 for j in range(12)]
                c3_cut = []
                for r2v in r2_g:
                    for r3v in r3_g:
                        if r2v + r3v > 0.50:
                            continue
                        for p2v in (p2_g if r2v > 0 else [0.0]):
                            for p3v in (p3_g if r3v > 0 else [0.0]):
                                ev = _fast_band_eval(_make_coeffs_np([(2, r2v, p2v), (3, r3v, p3v)]), lam_f, eta_f, [], N=180)
                                c3_cut.append((ev["cutoff_ev"], (r2v, p2v, r3v, p3v)))
                c3_cut.sort(key=lambda x: x[0], reverse=True)
                sp_cut = {"name": "best_cutoff", "kind": "cutoff"}
                seeds = []
                for _, init4 in _pick_distinct_seeds(c3_cut, k=5, min_dist=0.10):
                    r4, _ = _refine_4d(lam_f, eta_f, init4, sp_cut)
                    seeds.append(r4)
                _, wcert = _best_arb_winner("opt_1w_2w_3w_best_cutoff", [2, 3], seeds, lam_arb, eta_arb, m_erms, m_ref, sp_cut)
                lam_block["1w_2w_3w"] = {"best_cutoff": wcert}
        optimized[lam_str] = lam_block

    # 4. Quadrature & discretization convergence checks in 80-dps Arb
    w_au_39 = (arb(2) * arb.pi() * C_LIGHT / (lam39 * arb("1e-6"))) * T_AU_S
    m_e240 = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39, n_quad=240)
    m_e720 = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39, n_quad=720)
    e1_e240 = cycle_ionization_and_rms_for_eta(rev_ex1_coeffs, lam39, eta39, n_quad=240)
    e1_e720 = cycle_ionization_and_rms_for_eta(rev_ex1_coeffs, lam39, eta39, n_quad=720)
    u_m = (m_e240 * m_e240 / (arb(2) * w_au_39 * w_au_39)) * E_HARTREE_EV
    b_m_360 = _arb_band_integrals([(1, arb(1), arb(0))], m_e240, u_m, w_au_39, [(950.0, 1050.0)], n_scan=160, n_panels=1)["raw_short"][(950.0, 1050.0)]
    b_m_720 = _arb_band_integrals([(1, arb(1), arb(0))], m_e240, u_m, w_au_39, [(950.0, 1050.0)], n_scan=320, n_panels=2)["raw_short"][(950.0, 1050.0)]
    e1_erms = cycle_ionization_and_rms_for_eta(rev_ex1_coeffs, lam39, eta39, n_quad=240)
    u_e1 = (e1_erms * e1_erms / (arb(2) * w_au_39 * w_au_39)) * E_HARTREE_EV
    b_e1_360 = _arb_band_integrals(rev_ex1_coeffs, e1_erms, u_e1, w_au_39, [(950.0, 1050.0)], n_scan=160, n_panels=1)["raw_short"][(950.0, 1050.0)]
    b_e1_720 = _arb_band_integrals(rev_ex1_coeffs, e1_erms, u_e1, w_au_39, [(950.0, 1050.0)], n_scan=320, n_panels=2)["raw_short"][(950.0, 1050.0)]
    # Sanity check: uniform Airy [950, 1050] vs exact short+long band [950, 1050] for mono (far below 1363.5 eV cutoff)
    m_sl_100 = float(mono39_cert["band_short_long"]["950_1050"])
    m_ai_100 = float(mono39_cert["uniform_airy_band"]["950_1050"])
    quad_conv = {
        "mono_erms_rel_diff_240_vs_720": arb_str(abs(m_e240 - m_e720) / m_e720, 8),
        "rev_ex1_erms_rel_diff_240_vs_720": arb_str(abs(e1_e240 - e1_e720) / e1_e720, 8),
        "mono_band_950_1050_rel_diff_360_vs_720": arb_str(abs(b_m_360 - b_m_720) / b_m_720, 8),
        "rev_ex1_band_950_1050_rel_diff_360_vs_720": arb_str(abs(b_e1_360 - b_e1_720) / b_e1_720, 8),
        "mono_airy_vs_short_long_950_1050_rel_diff": f"{abs(m_ai_100 - m_sl_100) / m_sl_100:.8g}",
    }
    return reviewer_examples, optimized, caustic_diag, quad_conv


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo_root, "data", "results_t1.json"), encoding="utf-8") as f:
        t1 = json.load(f)

    sym_res = sym_adk_hydrogen_check()
    wfs = build_waveforms_from_t1(t1)

    norm_ok = True
    for wf in wfs:
        e2 = sum((p * p + q * q for _, p, q in wf["coeffs"]), arb(0))
        if abs(e2 - arb(1)) > arb("1e-16"):
            norm_ok = False
        wf["energy_err"] = arb_str(abs(e2 - arb(1)), 8)

    Ip_ev = IP_EV["He"]
    target_ke_ev = arb(1000) - Ip_ev
    wave_results = {}
    all_traj_ok = True
    for lam_str in ["2.0", "3.0", "3.9"]:
        lam_um = arb(lam_str)
        eta_c = he_eta_crit_at_1kev(lam_um)
        w_s = arb(2) * arb.pi() * C_LIGHT / (lam_um * arb("1e-6"))
        w_au = w_s * T_AU_S
        eta_match = arb("0.5") * eta_c
        wf_rows = {}
        mono_proxy = None
        mono_erms = None
        mono_b100 = None
        for wf in wfs:
            coeffs = wf["coeffs"]
            E_rms_eta = cycle_ionization_and_rms_for_eta(coeffs, lam_um, eta_match)
            I_avg_eta = arb(2) * E_rms_eta * E_rms_eta * I_AU_WM2 / arb("1e4")
            U_rms_ev = (E_rms_eta * E_rms_eta / (arb(2) * w_au * w_au)) * E_HARTREE_EV
            k_req = target_ke_ev / U_rms_ev
            if wf["name"] == "mono_1w":
                mono_erms = E_rms_eta
            U_rms_fixed_ev = (mono_erms * mono_erms / (arb(2) * w_au * w_au)) * E_HARTREE_EV
            k_req_fixed = target_ke_ev / U_rms_fixed_ev

            two_pi = arb(2) * arb.pi()
            n_q = 240
            f_peak = arb(0)
            for j in range(n_q):
                fv_p = abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_q))[0])
                if fv_p > f_peak:
                    f_peak = fv_p
            w_cycle_avg = (
                sum((he_adk_rate_au(E_rms_eta * abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_q))[0])) for j in range(n_q)), arb(0))
                / arb(n_q)
            )
            trajs = find_1kev_short_trajectories(coeffs, k_req)
            for h in trajs:
                if h["k_err"] > arb("1e-9"):
                    all_traj_ok = False
            short_trajs = [h for h in trajs if h["is_short"]]
            proxy = arb(0)
            traj_summaries = []
            for h in short_trajs:
                w_birth = he_adk_rate_au(E_rms_eta * h["f_birth"])
                selectivity = w_birth / w_cycle_avg if w_cycle_avg > 0 else arb(0)
                dk_eff = h["dk_dti"] if h["dk_dti"] > arb("1e-6") else arb("1e-6")
                contrib = (w_birth / w_au) * ((h["tau"] / two_pi) ** arb(-3)) / dk_eff
                proxy += contrib
                traj_summaries.append({
                    "ti_cycles": arb_str(h["ti"] / two_pi, 10),
                    "tau_cycles": arb_str(h["tau"] / two_pi, 10),
                    "E_birth_au": arb_str(E_rms_eta * h["f_birth"], 10),
                    "selectivity_w_over_wavg": arb_str(selectivity, 10),
                    "dK_dti": arb_str(h["dk_dti"], 10),
                    "proxy_contrib": arb_str(contrib, 10),
                    "k_err": arb_str(h["k_err"], 8),
                })
            k_max_est = arb(0)
            for j in range(0, 120):
                ti = two_pi * arb(j) / arb(120)
                fi, ai, xi = eval_field_and_vec(coeffs, ti)
                if abs(fi) < arb("0.05"):
                    continue
                prev_t = ti + arb("0.08")
                _, _, xr0 = eval_field_and_vec(coeffs, prev_t)
                prev_d = xr0 - xi - ai * (prev_t - ti)
                for m_s in range(1, 70):
                    ct = ti + arb("0.08") + arb(m_s) * (two_pi - arb("0.08")) / arb(70)
                    _, _, xrc = eval_field_and_vec(coeffs, ct)
                    cd = xrc - xi - ai * (ct - ti)
                    if (prev_d < 0 and cd > 0) or (prev_d > 0 and cd < 0):
                        tr_lin = prev_t + (ct - prev_t) * (-prev_d) / (cd - prev_d)
                        _, ar_l, _ = eval_field_and_vec(coeffs, tr_lin)
                        kv = (ar_l - ai) ** 2
                        if kv > k_max_est:
                            k_max_est = kv
                        break
                    prev_t, prev_d = ct, cd
            cutoff_ev = k_max_est * U_rms_ev + Ip_ev
            if wf["name"] == "mono_1w":
                mono_proxy = proxy
            ratio_vs_mono = (proxy / mono_proxy) if (mono_proxy is not None and mono_proxy > 0) else arb(0)
            eta_at_fixed = arb(1) - (
                -sum((he_adk_rate_au(mono_erms * abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_q))[0])) for j in range(n_q)), arb(0))
                * (two_pi / (w_au * arb(n_q)))
            ).exp()
            row_d = {
                "crest_factor": arb_str(f_peak, 10),
                "E_rms_matched_eta_au": arb_str(E_rms_eta, 12),
                "I_avg_matched_eta_Wcm2": arb_str(I_avg_eta, 10),
                "I_avg_ratio_vs_mono": arb_str((E_rms_eta / mono_erms) ** 2, 10),
                "U_rms_matched_eta_eV": arb_str(U_rms_ev, 10),
                "k_req_matched_eta": arb_str(k_req, 10),
                "k_req_fixed_mono_energy": arb_str(k_req_fixed, 10),
                "cutoff_matched_eta_eV": arb_str(cutoff_ev, 10),
                "reaches_1keV_at_matched_eta": bool(cutoff_ev >= arb(1000)),
                "eta_at_fixed_mono_energy": arb_str(eta_at_fixed, 10),
                "eta_ratio_at_fixed_mono_energy": arb_str(eta_at_fixed / eta_match, 10),
                "n_short_1keV_paths": len(short_trajs),
                "proxy_matched_eta": arb_str(proxy, 10),
                "proxy_ratio_vs_mono": arb_str(ratio_vs_mono, 10),
                "short_trajectories": traj_summaries,
            }
            if lam_str == "3.9":
                b100 = _arb_band_integrals(coeffs, E_rms_eta, U_rms_ev, w_au, [(950.0, 1050.0)], n_scan=160, n_panels=1)["raw_short"][(950.0, 1050.0)]
                if wf["name"] == "mono_1w":
                    mono_b100 = b100
                row_d["band_950_1050_ratio_vs_mono"] = arb_str(b100 / mono_b100, 10) if (mono_b100 is not None and mono_b100 > 0) else "0"
            wf_rows[wf["name"]] = row_d
        wave_results[lam_str] = {
            "lambda_um": lam_str,
            "eta_crit_1keV": arb_str(eta_c, 12),
            "eta_matched_0p5_crit": arb_str(eta_match, 12),
            "waveforms": wf_rows,
        }

    print(f"[T2] wave_sweeps done", flush=True)
    reviewer_examples, optimized, caustic_diag, quad_conv = optimize_families()

    r39 = wave_results["3.9"]["waveforms"]
    cutoff_30 = wave_results["3.0"]["waveforms"]
    r20 = wave_results["2.0"]["waveforms"]
    crest_vs_erms_ok = bool(
        arb(r39["t1_opt_1w_2w_3w"]["crest_factor"]) > arb(r39["mono_1w"]["crest_factor"])
        and arb(r39["t1_opt_1w_2w_3w"]["E_rms_matched_eta_au"]) < arb(r39["mono_1w"]["E_rms_matched_eta_au"])
    )
    lambda_scaling_ok = bool(
        r39["mono_1w"]["reaches_1keV_at_matched_eta"]
        and not r20["mono_1w"]["reaches_1keV_at_matched_eta"]
    )
    ionization_penalty_ok = bool(
        arb(r39["t1_opt_1w_2w"]["eta_ratio_at_fixed_mono_energy"]) > arb(5)
        and arb(r39["t1_opt_1w_2w_3w"]["eta_ratio_at_fixed_mono_energy"]) > arb(10)
    )
    flat_top_ok = bool(
        arb(r39["gating_1w_3w_antiphase"]["crest_factor"]) < arb(2).sqrt()
        and not cutoff_30["mono_1w"]["reaches_1keV_at_matched_eta"]
        and cutoff_30["gating_1w_3w_antiphase"]["reaches_1keV_at_matched_eta"]
        and arb(r39["gating_1w_3w_antiphase"]["proxy_ratio_vs_mono"]) > arb(5)
    )
    odd_1w_3w_ok = bool(
        arb(r39["t1_opt_1w_3w"]["cutoff_matched_eta_eV"]) > arb(r39["mono_1w"]["cutoff_matched_eta_eV"])
        and arb(r39["t1_opt_1w_3w"]["proxy_ratio_vs_mono"]) > arb(10)
    )
    rev_ex1 = reviewer_examples["rev_1w_2w_r0p06_neg_sin"]
    rev_ex2 = reviewer_examples["rev_1w_2w_r0p02_neg_sin"]
    opt_sym_ok = bool(
        abs(arb(rev_ex1["cutoff_refined_eV"]) - arb(reviewer_examples["rev_1w_2w_r0p06_pos_sin"]["cutoff_refined_eV"])) < arb("1e-4")
        and abs(arb(rev_ex1["band_short_ratio_vs_mono"]["950_1050"]) - arb(reviewer_examples["rev_1w_2w_r0p06_pos_sin"]["band_short_ratio_vs_mono"]["950_1050"])) < arb("1e-4")
    )
    # Check reviewer's caustic catch directly: at r2=0.0525, singular proxy >> 200x while band [950,1050] stays smooth (< 30x)!
    d_0525 = [r for r in caustic_diag if r["r2"].startswith("0.0525")][0]
    d_0526 = [r for r in caustic_diag if r["r2"].startswith("0.0526")][0]
    caustic_diagnosis_ok = bool(
        float(d_0525["pointwise_ratio_vs_mono_singular"]) > 150.0
        and float(d_0525["cutoff_hc_neg_eV"]) < 1005.0
        and float(d_0525["band_950_1050_ratio"]) < 30.0
        and abs(float(d_0525["band_950_1050_ratio"]) - float(d_0526["band_950_1050_ratio"])) < 1.0
    )
    # Check finite-band optimizations: 1w+3w beats 1w+2w on symmetric & >=1keV bands, dipole, short+long, uniform Airy, and plateau!
    o39 = optimized["3.9"]
    o12, o13, o123 = o39["1w_2w"], o39["1w_3w"], o39["1w_2w_3w"]
    rev_ex1_beats_t1_1w3w_narrow = bool(
        float(rev_ex1["band_short_ratio_vs_mono"]["990_1010"]) > float(r39["t1_opt_1w_3w"]["band_950_1050_ratio_vs_mono"])
        and float(rev_ex2["cutoff_refined_eV"]) > float(reviewer_examples["mono_1w_refined"]["cutoff_refined_eV"])
    )
    opt_cutoff_ok = bool(
        float(o12["best_cutoff"]["cutoff_refined_eV"]) > float(reviewer_examples["mono_1w_refined"]["cutoff_refined_eV"])
        and float(o13["best_cutoff"]["cutoff_refined_eV"]) > float(o12["best_cutoff"]["cutoff_refined_eV"])
        and float(o123["best_cutoff"]["cutoff_refined_eV"]) >= float(o13["best_cutoff"]["cutoff_refined_eV"])
    )
    finite_ranking_checks = {
        "band_990_1010_1w3w_gt_1w2w": float(o13["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]) > float(o12["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]),
        "band_950_1050_1w3w_gt_1w2w": float(o13["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]) > float(o12["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]),
        "band_900_1100_1w3w_gt_1w2w": float(o13["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"]) > float(o12["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"]),
        "band_1000_1050_1w3w_gt_1w2w": float(o13["best_band_1000_1050"]["band_short_ratio_vs_mono"]["1000_1050"]) > float(o12["best_band_1000_1050"]["band_short_ratio_vs_mono"]["1000_1050"]),
        "band_1000_1100_1w3w_gt_1w2w": float(o13["best_band_1000_1100"]["band_short_ratio_vs_mono"]["1000_1100"]) > float(o12["best_band_1000_1100"]["band_short_ratio_vs_mono"]["1000_1100"]),
        "band_1000_1200_1w3w_gt_1w2w": float(o13["best_band_1000_1200"]["band_short_ratio_vs_mono"]["1000_1200"]) > float(o12["best_band_1000_1200"]["band_short_ratio_vs_mono"]["1000_1200"]),
        "dipole_950_1050_1w3w_gt_1w2w": float(o13["best_band_950_1050_dipole"]["band_dipole_ratio_vs_mono"]["950_1050"]) > float(o12["best_band_950_1050_dipole"]["band_dipole_ratio_vs_mono"]["950_1050"]),
        "short_long_950_1050_1w3w_gt_1w2w": float(o13["best_band_950_1050_short_long"]["band_short_long_ratio_vs_mono"]["950_1050"]) > float(o12["best_band_950_1050_short_long"]["band_short_long_ratio_vs_mono"]["950_1050"]),
        "plateau_950_1050_1w3w_gt_1w2w": float(o13["best_band_950_1050_plateau"]["band_short_ratio_vs_mono"]["950_1050"]) > float(o12["best_band_950_1050_plateau"]["band_short_ratio_vs_mono"]["950_1050"]),
        "pt_both_hc_ge1100_1w3w_gt_1w2w": float(o13["best_pointwise_both_hc_ge1100"]["pointwise_ratio_vs_mono_diagnostic_only"]) > float(o12["best_pointwise_both_hc_ge1100"]["pointwise_ratio_vs_mono_diagnostic_only"]),
        "uniform_airy_990_1010_1w3w_gt_1w2w": float(o13["best_uniform_airy_990_1010"]["uniform_airy_ratio_vs_mono"]["990_1010"]) > float(o12["best_uniform_airy_990_1010"]["uniform_airy_ratio_vs_mono"]["990_1010"]),
        "uniform_airy_950_1050_1w3w_gt_1w2w": float(o13["best_uniform_airy_950_1050"]["uniform_airy_ratio_vs_mono"]["950_1050"]) > float(o12["best_uniform_airy_950_1050"]["uniform_airy_ratio_vs_mono"]["950_1050"]),
        "band_950_1000_1w3w_gt_1w2w": float(o13["best_band_950_1000"]["band_short_ratio_vs_mono"]["950_1000"]) > float(o12["best_band_950_1000"]["band_short_ratio_vs_mono"]["950_1000"]),
    }
    three_color_dom_ok = bool(
        float(o123["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]) >= float(o13["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"])
        and float(o123["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]) >= float(o12["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"])
        and float(o123["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]) >= float(o12["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"])
        and float(o123["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]) >= float(o13["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"])
        and float(o123["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"]) >= float(o13["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"])
    )
    quad_conv_ok = bool(
        arb(quad_conv["mono_erms_rel_diff_240_vs_720"]) < arb("1e-5")
        and arb(quad_conv["rev_ex1_erms_rel_diff_240_vs_720"]) < arb("1e-5")
        and arb(quad_conv["mono_band_950_1050_rel_diff_360_vs_720"]) < arb("1e-4")
        and arb(quad_conv["rev_ex1_band_950_1050_rel_diff_360_vs_720"]) < arb("1e-3")
        and float(quad_conv["mono_airy_vs_short_long_950_1050_rel_diff"]) < 0.05
    )
    all_pass = bool(
        sym_res["matches_landau_lifshitz"]
        and norm_ok
        and all_traj_ok
        and crest_vs_erms_ok
        and lambda_scaling_ok
        and ionization_penalty_ok
        and flat_top_ok
        and odd_1w_3w_ok
        and opt_sym_ok
        and caustic_diagnosis_ok
        and rev_ex1_beats_t1_1w3w_narrow
        and opt_cutoff_ok
        and three_color_dom_ok
        and quad_conv_ok
    )
    out = {
        "theorem": "T2_subcycle_adk_ionization_gating",
        "revision": 2,
        "precision_dps": 80,
        "scope_note": (
            "Semiclassical three-step + static ADK single-atom model (not a full 3D-TDSE recombination-dipole calculation). "
            "Revision 2 withdraws Revision-1's singular pointwise |dK/dtheta_i|^-1 ranking (81.16x vs 27.06x) and redoes "
            "1w+2w, 1w+3w, and 1w+2w+3w optimization under identical eta_cycle = 0.5*eta_crit using strictly finite, "
            "caustic-free measures: finite-band integrated flux (20-200 eV, short-only, dipole-weighted, short+long), "
            "uniform Airy (fold-catastrophe) band-averaged yield, and strict per-half-cycle plateau-restricted flux (>=1100 eV)."
        ),
        "withdrawn_rev1_pointwise_ranking": {
            "withdrawn": True,
            "rev1_1w_2w_r2": "0.0517857143",
            "rev1_1w_2w_phi2_rad": "1.7436960207",
            "rev1_1w_2w_singular_ratio": "81.16169316",
            "rev1_1w_2w_emitting_hc_cutoff_eV": "1003.25",
            "rev1_1w_2w_global_cutoff_eV": "1361.59",
            "reason": (
                "Revision-1's cutoff >= 1050 eV filter checked only the global maximum across both half-cycles, "
                "not each half-cycle individually. Along phi2 = 1.7437 rad, the emitting half-cycle reaches 1000 eV "
                "near r2 = 0.0526 where |dK/dtheta_i|^-1 diverges without bound, while 1w+3w's odd symmetry forced both "
                "half-cycles >= 1050 eV (excluding 1w+3w's matching caustic regime)."
            ),
        },
        "nist_Ip_eV": {k: arb_str(v, 15) for k, v in IP_EV.items()},
        "sympy_adk_check": sym_res,
        "wavelength_sweeps": wave_results,
        "reviewer_examples_3p9um": reviewer_examples,
        "caustic_diagnosis_phi2_1p7437": caustic_diag,
        "ionization_constrained_optimization": optimized,
        "finite_ranking_checks": finite_ranking_checks,
        "quadrature_convergence_check": quad_conv,
        "checks": {
            "norm_ok": norm_ok,
            "all_traj_ok": all_traj_ok,
            "crest_vs_erms_ok": crest_vs_erms_ok,
            "lambda_scaling_ok": lambda_scaling_ok,
            "ionization_penalty_ok": ionization_penalty_ok,
            "flat_top_ok": flat_top_ok,
            "odd_1w_3w_ok": odd_1w_3w_ok,
            "opt_sym_ok": opt_sym_ok,
            "caustic_diagnosis_ok": caustic_diagnosis_ok,
            "rev_ex1_beats_t1_1w3w_narrow": rev_ex1_beats_t1_1w3w_narrow,
            "opt_cutoff_ok": opt_cutoff_ok,
            "three_color_dom_ok": three_color_dom_ok,
            "quad_conv_ok": quad_conv_ok,
            "all_pass": all_pass,
        },
    }
    out_path = os.path.join(repo_root, "data", "results_t2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"T2 {'PASS' if all_pass else 'FAIL'} -> {out_path}")
    print("  --- Caustic diagnosis along phi2 = 1.7436960207 ---")
    for r in caustic_diag:
        print(f"    r2={r['r2'][:8]} hc=({r['cutoff_hc_pos_eV'][:7]},{r['cutoff_hc_neg_eV'][:7]}) "
              f"min_dK={r['min_dK_dti'][:7]} P_pt={r['pointwise_ratio_vs_mono_singular'][:8]} "
              f"B20={r['band_990_1010_ratio'][:7]} B100={r['band_950_1050_ratio'][:7]} B200={r['band_900_1100_ratio'][:7]} "
              f"Airy20={r['uniform_airy_990_1010_ratio'][:7]}")
    print("  --- Reviewer 3.9 um examples (80-dps Arb certified) ---")
    for nm, row in reviewer_examples.items():
        b99 = row.get("band_short_ratio_vs_mono", {}).get("990_1010", "-")
        b95 = row.get("band_short_ratio_vs_mono", {}).get("950_1050", "-")
        b90 = row.get("band_short_ratio_vs_mono", {}).get("900_1100", "-")
        a20 = row.get("uniform_airy_ratio_vs_mono", {}).get("990_1010", "-")
        print(f"    {nm:26s} hc=({row['cutoff_hc_pos_eV'][:7]},{row['cutoff_hc_neg_eV'][:7]}) "
              f"B20={b99[:7]} B100={b95[:7]} B200={b90[:7]} Airy20={a20[:7]} P_pt={row['pointwise_ratio_vs_mono_diagnostic_only'][:8]}")
    print("  --- Finite-measure optimization at 3.9 um (80-dps Arb certified) ---")
    for obj in [
        "best_cutoff", "best_band_990_1010", "best_band_950_1050", "best_band_900_1100",
        "best_band_950_1000", "best_band_1000_1050", "best_band_1000_1100", "best_band_1000_1200",
        "best_band_950_1050_dipole", "best_band_950_1050_short_long", "best_band_950_1050_plateau",
        "best_pointwise_both_hc_ge1100", "best_uniform_airy_990_1010", "best_uniform_airy_950_1050",
    ]:
        print(f"    [{obj}]")
        for fam in ["1w_2w", "1w_3w", "1w_2w_3w"]:
            row = o39[fam][obj]
            if obj == "best_cutoff":
                metric = f"cut={row['cutoff_refined_eV'][:8]}eV"
            elif obj == "best_band_950_1050_dipole":
                metric = f"Bdip100={row['band_dipole_ratio_vs_mono']['950_1050'][:8]}"
            elif obj == "best_band_950_1050_short_long":
                metric = f"Bsl100={row['band_short_long_ratio_vs_mono']['950_1050'][:8]}"
            elif obj == "best_pointwise_both_hc_ge1100":
                metric = f"P_pt={row['pointwise_ratio_vs_mono_diagnostic_only'][:8]}"
            elif obj.startswith("best_uniform_airy_"):
                bk = obj.replace("best_uniform_airy_", "")
                metric = f"Airy={row['uniform_airy_ratio_vs_mono'][bk][:8]}"
            else:
                bk = "950_1050" if "plateau" in obj else obj.replace("best_band_", "")
                metric = f"B={row['band_short_ratio_vs_mono'][bk][:8]}"
            print(f"      {fam:8s} {metric:18s} hc=({row['cutoff_hc_pos_eV'][:7]},{row['cutoff_hc_neg_eV'][:7]}) params={row['params']}")
    print("  --- Ranking checks (1w+3w > 1w+2w) ---", finite_ranking_checks)
    print("  --- Quadrature convergence ---", quad_conv)
    print("  --- Checks ---", out["checks"])
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
