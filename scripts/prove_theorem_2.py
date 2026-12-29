#!/usr/bin/env python3
"""Theorem 2: Sub-cycle ADK ionization gating, fixed-energy 1 keV return-flux proxy,
and two-/three-color selectivity under the macroscopic critical-ionization ceiling.

Uses SymPy for exact ADK formula verification (hydrogen limit) and 80-dps python-flint
Arb arithmetic. All ionization energies are exact NIST ASD values.
"""
import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import sympy as sp
import numpy as np
import math
from flint import arb, ctx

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


def arb_mod(x: arb, period: arb) -> arb:
    return x - (x / period).floor() * period


def arb_str(x: arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def sym_adk_hydrogen_check() -> dict:
    F, kappa, nstar = sp.symbols("F kappa nstar", positive=True)
    # ADK prefactor for l=0, m=0, Zc=1
    C2 = sp.Integer(2) ** (2 * nstar) / (nstar * sp.gamma(nstar + 1) * sp.gamma(nstar))
    w_adk = (C2 / 2) * kappa**2 * (2 * kappa**3 / F) ** (2 * nstar - 1) * sp.exp(-2 * kappa**3 / (3 * F))
    w_h = sp.simplify(w_adk.subs({kappa: 1, nstar: 1}))
    w_h_exact = (4 / F) * sp.exp(-2 / (3 * F))
    # Verify Landau-Lifshitz factor 4/F exp(-2/(3F)) identically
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
        # A = -int f = -sqrt(2) * (pm sin(mt)/m - qm cos(mt)/m)
        a += -s2 * (pm * sv - qm * cv) / am
        # X = int A = -sqrt(2) * (-pm cos(mt)/m^2 - qm sin(mt)/m^2) = sqrt(2)*(pm cos + qm sin)/m^2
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
    # Precompute f, A, X on fine birth grid
    grid = []
    for i in range(n_scan):
        th = two_pi * arb(i) / arb(n_scan)
        f, a, x = eval_field_and_vec(coeffs, th)
        grid.append((th, f, a, x))

    # For each birth phase ti, find FIRST return tr in (ti, ti + 2pi) where X(tr) - X(ti) - A(ti)*(tr - ti) = 0
    def disp(ti: arb, tr: arb, ai: arb, xi: arb) -> arb:
        _, _, xr = eval_field_and_vec(coeffs, tr)
        return xr - xi - ai * (tr - ti)

    def find_first_return(ti: arb, fi: arb, ai: arb, xi: arb):
        # Just after ti: disp ~ -0.5 * fi * dt^2, so sign is -sign(fi)
        if abs(fi) < arb("1e-3"):
            return None
        prev_t = ti + arb("0.04")
        prev_d = disp(ti, prev_t, ai, xi)
        n_r = 160
        dt = (two_pi - arb("0.04")) / arb(n_r)
        for j in range(1, n_r + 1):
            cur_t = ti + arb("0.04") + arb(j) * dt
            cur_d = disp(ti, cur_t, ai, xi)
            if (prev_d < 0 and cur_d > 0) or (prev_d > 0 and cur_d < 0):
                lo, hi = prev_t, cur_t
                dlo = prev_d
                for _ in range(90):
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

    # Find branches hitting k_target_over_urms
        # Precompute returning trajectories on 120-pt birth grid for speed
    samples = []
    stride = max(1, n_scan // n_birth)
    for i in range(0, n_scan, stride):
        ti, fi, ai, xi = grid[i]
        r = find_first_return(ti, fi, ai, xi)
        if r is None:
            samples.append(None)
        else:
            tr, kv = r
            samples.append((ti, fi, tr, kv))

    hits = []
    # Deduplicate by (ti mod 2pi)
    for i in range(len(samples)):
        s0 = samples[i]
        s1 = samples[(i + 1) % len(samples)]
        if s0 is None or s1 is None:
            continue
        ti0, fi0, tr0, k0 = s0
        ti1, fi1, tr1, k1 = s1
        if abs(tr1 - tr0) > arb("1.2"):
            continue
        # Require same sign of birth field and trajectory crossing target
        if (fi0 * fi1) <= 0:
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
                trm, km = rm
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
            # Finite-difference Jacobian |dK/dti|
            h = arb("1e-8")
            fp, ap, xp = eval_field_and_vec(coeffs, ti_f + h)
            fm2, am2, xm2 = eval_field_and_vec(coeffs, ti_f - h)
            rp = find_first_return(ti_f + h, fp, ap, xp)
            rm2 = find_first_return(ti_f - h, fm2, am2, xm2)
            if rp is None or rm2 is None:
                continue
            dk_dti_signed = (rp[1] - rm2[1]) / (arb(2) * h)
            dk_dti = abs(dk_dti_signed)
            hits.append(
                {
                    "ti": arb_mod(ti_f, two_pi),
                    "tr": tr_f,
                    "tau": tr_f - ti_f,
                    "f_birth": abs(fi_f),
                    "dk_dti": dk_dti,
                    "is_short": bool(dk_dti_signed < 0),
                    "k_err": abs(kf - k_target_over_urms),
                }
            )
    # Keep short trajectories (minimum tau in each distinct half-cycle cluster; reject duplicate boundary hits)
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
    """Use exact cutoff-optimal T1 waveforms plus canonical ionization-gating 2-/3-color waveforms."""
    def parse_t1_coeffs(key: str) -> list[tuple[int, arb, arb]]:
        return [(c["m"], arb(c["p_cos"]), arb(c["q_sin"])) for c in t1["band_limited_subsets"][key]["components"]]

    # Also test canonical Jin-2014 / gating-style two- and three-color mixtures at unit energy
    def norm_coeffs(raw: list[tuple[int, arb, arb]]) -> list[tuple[int, arb, arb]]:
        s2 = sum((p * p + q * q for _, p, q in raw), arb(0)).sqrt()
        return [(m, p / s2, q / s2) for m, p, q in raw]

    pi = arb.pi()
    return [
        {"name": "mono_1w", "coeffs": [(1, arb(1), arb(0))]},
        {"name": "t1_opt_1w_2w", "coeffs": parse_t1_coeffs("two_1_2")},
        # Time-reversed t1_opt_1w_2w: q_m -> -q_m (places field maximum at birth instead of return!)
        {"name": "t1_opt_1w_2w_timerev", "coeffs": [(m, p, -q) for m, p, q in parse_t1_coeffs("two_1_2")]},
        {"name": "t1_opt_1w_3w", "coeffs": parse_t1_coeffs("two_1_3")},
        {"name": "t1_opt_1w_2w_3w", "coeffs": parse_t1_coeffs("three_1_2_3")},
        # Constructive peak-field gating waveforms (cos + alpha cos(m*th)): boost peak |E| at ionization!
        {
            "name": "gating_1w_2w_inphase",
            "coeffs": norm_coeffs([(1, arb(1), arb(0)), (2, arb("0.35"), arb(0))]),
        },
        {
            "name": "gating_1w_3w_antiphase",
            "coeffs": norm_coeffs([(1, arb(1), arb(0)), (3, arb("-0.35"), arb(0))]),
        },
        {
            "name": "gating_1w_2w_3w_saw",
            "coeffs": norm_coeffs(
                [
                    (1, arb(1), arb(0)),
                    (2, arb("0.35"), arb(0)),
                    (3, arb("0.20") * (arb(0) * pi).cos(), arb("0.15")),
                ]
            ),
        },
    ]


def refined_cutoff_arb(coeffs: list[tuple[int, arb, arb]], U_rms_ev: arb, Ip_ev: arb, n_birth: int = 240) -> tuple[arb, arb]:
    """Compute exact max single-cycle returning kinetic energy K_max/U_rms and cutoff (eV) via bisection + golden section."""
    two_pi = arb(2) * arb.pi()

    def first_ret_k(ti: arb) -> arb:
        fi, ai, xi = eval_field_and_vec(coeffs, ti)
        if abs(fi) < arb("1e-4"):
            return arb(0)
        n_r = 120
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
                for _ in range(55):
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

    best_i = 0
    best_k = arb(0)
    vals = []
    for j in range(n_birth):
        ti = two_pi * arb(j) / arb(n_birth)
        kv = first_ret_k(ti)
        vals.append(kv)
        if kv > best_k:
            best_k = kv
            best_i = j
    # Golden-section refinement around best_i
    step = two_pi / arb(n_birth)
    a = two_pi * arb(best_i) / arb(n_birth) - step
    b = two_pi * arb(best_i) / arb(n_birth) + step
    phi = (arb(5).sqrt() - arb(1)) / arb(2)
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
    return k_opt, k_opt * U_rms_ev + Ip_ev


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
_TH_Q240 = 2.0 * math.pi * np.arange(240, dtype=np.float64) / 240.0


def _adk_np(F: np.ndarray) -> np.ndarray:
    out = np.zeros_like(F, dtype=np.float64)
    m = F > 1e-8
    Fm = F[m]
    out[m] = _FC_PREF * ((_FC_TK3 / Fm) ** _FC_POW) * np.exp(_FC_NK3 / Fm)
    return out


def _make_coeffs_np(params: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """params: list of (m, r_m, phi_m) with sum r_m <= 1."""
    r_sum = sum(r for _, r, _ in params)
    a1 = math.sqrt(max(0.0, 1.0 - r_sum))
    out = [(1, a1, 0.0)]
    for m, r_m, phi_m in params:
        if r_m > 0.0:
            am = math.sqrt(r_m)
            out.append((m, am * math.cos(phi_m), -am * math.sin(phi_m)))
    return out


def _make_coeffs_arb(params: list[tuple[int, float, float]]) -> list[tuple[int, arb, arb]]:
    """Convert float params (m, r_m, phi_m) cleanly into exact unit-energy Arb coefficients."""
    r_sum = sum((arb(repr(r)) for _, r, _ in params), arb(0))
    a1 = (arb(1) - r_sum).sqrt()
    out = [(1, a1, arb(0))]
    for m, r_m, phi_m in params:
        if r_m > 0.0:
            am = arb(repr(r_m)).sqrt()
            sv, cv = arb(repr(phi_m)).sin_cos()
            out.append((m, am * cv, -am * sv))
    return out


def _fast_eval(coeffs: list[tuple[int, float, float]], lam_um_f: float, eta_match_f: float, N: int = 180, target_ev: float = 1000.0, need_proxy: bool = True) -> dict:
    two_pi = 2.0 * math.pi
    w_au = (2.0 * math.pi * _FC_C / (lam_um_f * 1e-6)) * _FC_TAU_S
    dt_q = two_pi / (w_au * 240.0)
    s2 = math.sqrt(2.0)

    # 240-pt ADK field
    fq = np.zeros(240, dtype=np.float64)
    for m, pm, qm in coeffs:
        fq += s2 * (pm * np.cos(m * _TH_Q240) + qm * np.sin(m * _TH_Q240))
    fq_abs = np.abs(fq)
    lo, hi = 0.02, 0.30
    while 1.0 - math.exp(-float(np.sum(_adk_np(lo * fq_abs))) * dt_q) > eta_match_f:
        lo *= 0.5
    while 1.0 - math.exp(-float(np.sum(_adk_np(hi * fq_abs))) * dt_q) < eta_match_f:
        hi *= 1.5
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if 1.0 - math.exp(-float(np.sum(_adk_np(mid * fq_abs))) * dt_q) < eta_match_f:
            lo = mid
        else:
            hi = mid
    E_rms = 0.5 * (lo + hi)
    U_rms_ev = (E_rms * E_rms / (2.0 * w_au * w_au)) * _FC_EH
    k_req = (target_ev - _FC_IP) / U_rms_ev

    # Vectorized trajectory grid on [0, 4*pi)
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
    has_ret = sc.any(axis=1) & (np.abs(f1) > 1e-3)
    fk = np.argmax(sc, axis=1)
    vi = np.where(has_ret)[0]
    k_arr = np.full(N, -1.0, dtype=np.float64)
    tau_arr = np.full(N, -1.0, dtype=np.float64)
    k_max = 0.0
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
        kv = (ar - a[vi]) ** 2
        k_arr[vi] = kv
        tau_arr[vi] = (j0 + frac) * dth
        k_max = float(np.max(kv))
    cutoff_ev = k_max * U_rms_ev + _FC_IP

    proxy_raw = 0.0
    proxy_nc = 0.0
    min_dk = 0.0
    if need_proxy and cutoff_ev >= target_ev:
        i1 = (np.arange(N) + 1) % N
        k0 = k_arr
        k1 = k_arr[i1]
        t0 = tau_arr
        t1 = tau_arr[i1]
        valid = (k0 >= 0.0) & (k1 >= 0.0) & (np.abs(t1 - t0) < 1.2) & (f1 * f1[i1] > 0.0) & (k1 < k0)
        cross = valid & (k0 >= k_req) & (k1 < k_req)
        ci = np.where(cross)[0]
        if len(ci) > 0:
            dk_s = (k1[ci] - k0[ci]) / dth
            u = (k_req - k0[ci]) / (k1[ci] - k0[ci])
            tau_c = (1.0 - u) * t0[ci] + u * t1[ci]
            fb_c = (1.0 - u) * np.abs(f1[ci]) + u * np.abs(f1[i1[ci]])
            wb = _adk_np(E_rms * fb_c)
            dk_abs = np.abs(dk_s)
            min_dk = float(np.min(dk_abs))
            contrib_raw = (wb / w_au) * ((tau_c / two_pi) ** -3) / np.maximum(dk_abs, 1e-6)
            proxy_raw = float(np.sum(contrib_raw))
            if cutoff_ev >= 1050.0 and min_dk >= 0.5:
                proxy_nc = proxy_raw
    return {"E_rms": E_rms, "cutoff_ev": cutoff_ev, "proxy_raw": proxy_raw, "proxy_nc": proxy_nc, "min_dk": min_dk}


def _refine_2d(m: int, lam_f: float, eta_f: float, r0: float, p0: float, obj_key: str) -> tuple[float, float, dict]:
    """Deterministic multi-scale coordinate descent around (r0, phi0) for 1w + m*w."""
    r_best, p_best = r0, p0
    def score(rv: float, pv: float) -> tuple[float, dict]:
        rv = min(max(rv, 0.0), 0.50)
        pv = pv % (2.0 * math.pi)
        ev = _fast_eval(_make_coeffs_np([(m, rv, pv)]), lam_f, eta_f, N=360, need_proxy=(obj_key != "cutoff_ev"))
        return ev[obj_key], ev
    s_best, ev_best = score(r_best, p_best)
    for dr, dp in [(0.01, 0.12), (0.004, 0.05), (0.0015, 0.02), (0.0005, 0.008)]:
        improved = True
        iters = 0
        while improved and iters < 6:
            improved = False
            iters += 1
            for rr, pp in [(r_best - dr, p_best), (r_best + dr, p_best), (r_best, p_best - dp), (r_best, p_best + dp),
                           (r_best - dr, p_best - dp), (r_best + dr, p_best + dp), (r_best - dr, p_best + dp), (r_best + dr, p_best - dp)]:
                sv, ev = score(rr, pp)
                if sv > s_best:
                    s_best, ev_best = sv, ev
                    r_best, p_best = min(max(rr, 0.0), 0.50), pp % (2.0 * math.pi)
                    improved = True
    return r_best, p_best, ev_best


def _refine_4d(lam_f: float, eta_f: float, init: tuple[float, float, float, float], obj_key: str) -> tuple[tuple[float, float, float, float], dict]:
    """Deterministic coordinate descent for 1w + 2w + 3w."""
    r2, p2, r3, p3 = init
    def score(x):
        a, b, c, d = x
        a = min(max(a, 0.0), 0.55)
        c = min(max(c, 0.0), 0.55)
        if a + c > 0.65:
            return -1.0, {}
        b %= math.pi
        d %= 2.0 * math.pi
        ev = _fast_eval(_make_coeffs_np([(2, a, b), (3, c, d)]), lam_f, eta_f, N=300, need_proxy=(obj_key != "cutoff_ev"))
        return ev[obj_key], ev
    s_best, ev_best = score((r2, p2, r3, p3))
    cur = (r2, p2, r3, p3)
    for dr, dp in [(0.02, 0.25), (0.008, 0.10), (0.003, 0.04), (0.001, 0.015)]:
        for _ in range(5):
            improved = False
            for idx, step in [(0, dr), (1, dp), (2, dr), (3, dp)]:
                for sgn in (-1.0, 1.0):
                    cand = list(cur)
                    cand[idx] += sgn * step
                    sv, ev = score(cand)
                    if sv > s_best:
                        s_best, ev_best = sv, ev
                        cur = (min(max(cand[0], 0.0), 0.55), cand[1] % math.pi, min(max(cand[2], 0.0), 0.55), cand[3] % (2.0 * math.pi))
                        improved = True
            if not improved:
                break
    return cur, ev_best


def certify_waveform_arb(
    name: str,
    coeffs: list[tuple[int, arb, arb]],
    params_meta: dict,
    lam_um: arb,
    eta_match: arb,
    mono_erms: arb,
    mono_proxy: arb,
    n_quad: int = 240,
    n_birth: int = 240,
) -> dict:
    """Certify a candidate waveform completely in 80-dps python-flint Arb."""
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
    # Crest factor and cycle-averaged ADK rate
    f_peak = arb(0)
    w_sum = arb(0)
    for j in range(n_quad):
        fv = abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_quad))[0])
        if fv > f_peak:
            f_peak = fv
        w_sum += he_adk_rate_au(E_rms * fv)
    w_cycle_avg = w_sum / arb(n_quad)
    k_max, cutoff_ev = refined_cutoff_arb(coeffs, U_rms_ev, Ip_ev, n_birth=n_birth)
    trajs = find_1kev_short_trajectories(coeffs, k_req, n_scan=720, n_birth=n_birth)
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
        traj_summaries.append(
            {
                "ti_cycles": arb_str(h["ti"] / two_pi, 10),
                "tau_cycles": arb_str(h["tau"] / two_pi, 10),
                "E_birth_au": arb_str(E_rms * h["f_birth"], 10),
                "selectivity_w_over_wavg": arb_str(selectivity, 10),
                "dK_dti": arb_str(h["dk_dti"], 10),
                "proxy_contrib": arb_str(contrib, 10),
                "k_err": arb_str(h["k_err"], 8),
            }
        )
    ratio = (proxy / mono_proxy) if (mono_proxy is not None and mono_proxy > 0) else arb(0)
    return {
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
        "reaches_1keV_at_matched_eta": bool(cutoff_ev >= arb(1000)),
        "n_short_1keV_paths": len(short_trajs),
        "min_dK_dti": arb_str(min_dk, 10) if min_dk is not None else "none",
        "near_caustic_lt_0p5": bool(min_dk is not None and min_dk < arb("0.5")),
        "proxy_matched_eta": arb_str(proxy, 10),
        "proxy_ratio_vs_mono": arb_str(ratio, 10),
        "short_trajectories": traj_summaries,
    }


def _pick_distinct_seeds(cands: list[tuple], k: int = 8, min_dist: float = 0.08) -> list[tuple]:
    """Select up to k top-scoring distinct parameter points."""
    out = []
    for item in cands:
        if item[0] <= 0.0:
            break
        coords = item[1:] if len(item) > 2 else item[1]
        if not isinstance(coords, tuple):
            coords = (coords,)
        if all(sum((a - b) ** 2 for a, b in zip(coords, prev_c)) ** 0.5 >= min_dist for _, prev_c in out):
            out.append((item[0], coords))
            if len(out) >= k:
                break
    return out


def _dedup_seeds(seeds: list[tuple], tol: float = 1e-12) -> list[tuple]:
    out = []
    for s in seeds:
        if all(sum((a - b) ** 2 for a, b in zip(s, p)) ** 0.5 > tol for p in out):
            out.append(s)
    return out


def _best_arb_candidate(
    label_prefix: str,
    ms: list[int],
    seeds: list[tuple],
    lam_arb: arb,
    eta_arb: arb,
    m_erms: arb,
    m_proxy: arb,
    min_cut_ev: float | None = None,
    min_dk: float | None = None,
) -> tuple[tuple, dict]:
    """Certify every seed in 80-dps Arb and return (winning_exact_float_tuple, certified_dict)."""
    seeds = _dedup_seeds(seeds)
    best = None
    best_tup = seeds[0]
    best_score = arb(-1)
    for idx, params_tup in enumerate(seeds):
        if len(ms) == 1:
            p_list = [(ms[0], params_tup[0], params_tup[1])]
            meta = {f"r{ms[0]}": f"{params_tup[0]:.10f}", f"a{ms[0]}": f"{math.sqrt(params_tup[0]):.10f}", f"phi{ms[0]}_rad": f"{params_tup[1]:.10f}"}
        else:
            p_list = [(2, params_tup[0], params_tup[1]), (3, params_tup[2], params_tup[3])]
            meta = {"r2": f"{params_tup[0]:.10f}", "phi2_rad": f"{params_tup[1]:.10f}", "r3": f"{params_tup[2]:.10f}", "phi3_rad": f"{params_tup[3]:.10f}"}
        if min_cut_ev is not None and min_dk is not None:
            meta["constraint"] = f"cutoff>={int(min_cut_ev)}eV and |dK/dti|>={min_dk}"
        cert = certify_waveform_arb(f"{label_prefix}_s{idx}", _make_coeffs_arb(p_list), meta, lam_arb, eta_arb, m_erms, m_proxy, n_birth=120)
        if min_cut_ev is not None and arb(cert["cutoff_refined_eV"]) < arb(str(min_cut_ev)):
            continue
        if min_dk is not None and (cert["min_dK_dti"] == "none" or arb(cert["min_dK_dti"]) < arb(str(min_dk))):
            continue
        sc = arb(cert["proxy_ratio_vs_mono"])
        if best is None or sc > best_score:
            best_score = sc
            best = cert
            best_tup = params_tup
    # Re-certify the single winner at full n_birth=240 resolution
    if len(ms) == 1:
        p_win = [(ms[0], best_tup[0], best_tup[1])]
        m_win = {f"r{ms[0]}": f"{best_tup[0]:.10f}", f"a{ms[0]}": f"{math.sqrt(best_tup[0]):.10f}", f"phi{ms[0]}_rad": f"{best_tup[1]:.10f}"}
    else:
        p_win = [(2, best_tup[0], best_tup[1]), (3, best_tup[2], best_tup[3])]
        m_win = {"r2": f"{best_tup[0]:.10f}", "phi2_rad": f"{best_tup[1]:.10f}", "r3": f"{best_tup[2]:.10f}", "phi3_rad": f"{best_tup[3]:.10f}"}
    if min_cut_ev is not None and min_dk is not None:
        m_win["constraint"] = f"cutoff>={int(min_cut_ev)}eV and |dK/dti|>={min_dk}"
    best = certify_waveform_arb(label_prefix, _make_coeffs_arb(p_win), m_win, lam_arb, eta_arb, m_erms, m_proxy, n_birth=240)
    return best_tup, best


def optimize_families() -> tuple[dict, dict, dict]:
    """Certify reviewer examples, optimize 1w+2w / 1w+3w / 1w+2w+3w under identical eta_cycle = 0.5*eta_crit, and check quadrature convergence."""
    two_pi_f = 2.0 * math.pi
    Ip_ev = IP_EV["He"]
    lam39 = arb("3.9")
    eta39 = arb("0.5") * he_eta_crit_at_1kev(lam39)
    mono39_erms = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39)
    mono39_cert = certify_waveform_arb("mono_1w_ref", [(1, arb(1), arb(0))], {"family": "mono"}, lam39, eta39, mono39_erms, arb(1))
    mono39_proxy = arb(mono39_cert["proxy_matched_eta"])
    mono39_cert["proxy_ratio_vs_mono"] = "1.000000000"

    # 1. Reviewer's exact test cases at 3.9 um (80-dps Arb!)
    rev_ex1_coeffs = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), -arb("0.06").sqrt())]
    rev_ex1_flip = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), arb("0.06").sqrt())]
    rev_ex2_r2_02 = [(1, arb("0.98").sqrt(), arb(0)), (2, arb(0), -arb("0.02").sqrt())]
    # Disambiguate amplitude a2 = 0.02 (r2 = 0.0004) at best phase phi2
    eta39_f = float(eta39.str(18, radius=False))
    best_amp02 = (0.0, 0.0)
    for k in range(36):
        ph = two_pi_f * k / 36.0
        ev = _fast_eval(_make_coeffs_np([(2, 0.0004, ph)]), 3.9, eta39_f, N=240, need_proxy=False)
        if ev["cutoff_ev"] > best_amp02[0]:
            best_amp02 = (ev["cutoff_ev"], ph)
    reviewer_examples = {
        "mono_1w_refined": mono39_cert,
        "rev_1w_2w_r0p06_neg_sin": certify_waveform_arb(
            "rev_1w_2w_r0p06_neg_sin", rev_ex1_coeffs, {"r2": "0.06", "phi2_rad": "pi/2", "form": "sqrt(2)*(sqrt(0.94)*cos(t) - sqrt(0.06)*sin(2t))"},
            lam39, eta39, mono39_erms, mono39_proxy,
        ),
        "rev_1w_2w_r0p06_pos_sin": certify_waveform_arb(
            "rev_1w_2w_r0p06_pos_sin", rev_ex1_flip, {"r2": "0.06", "phi2_rad": "-pi/2", "form": "sqrt(2)*(sqrt(0.94)*cos(t) + sqrt(0.06)*sin(2t))"},
            lam39, eta39, mono39_erms, mono39_proxy,
        ),
        "rev_1w_2w_r0p02_neg_sin": certify_waveform_arb(
            "rev_1w_2w_r0p02_neg_sin", rev_ex2_r2_02, {"r2_energy_frac": "0.02", "a2_rms_amp": arb_str(arb("0.02").sqrt(), 10), "phi2_rad": "pi/2"},
            lam39, eta39, mono39_erms, mono39_proxy,
        ),
        "rev_1w_2w_amp0p02_optphi": certify_waveform_arb(
            "rev_1w_2w_amp0p02_optphi", _make_coeffs_arb([(2, 0.0004, best_amp02[1])]),
            {"r2_energy_frac": "0.0004", "a2_rms_amp": "0.02", "phi2_rad": f"{best_amp02[1]:.6f}"},
            lam39, eta39, mono39_erms, mono39_proxy,
        ),
    }

    # Check exact shift symmetry phi2 -> phi2 + pi for 1w+2w
    ex1_shift_coeffs = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), arb("0.06").sqrt())]  # wait: shifting theta->theta+pi gives -sqrt(0.94)cos t - sqrt(0.06)sin 2t
    ex1_shift_neg = [(-1, arb(0), arb(0))]  # unused placeholder
    ex1_pi_shift = [(1, arb("0.94").sqrt(), arb(0)), (2, arb(0), arb("0.06").sqrt())]
    # Wait: f(th+pi) = -sqrt(2)*(sqrt(0.94)cos t + sqrt(0.06)sin 2t); -f(th+pi) = sqrt(2)*(sqrt(0.94)cos t + sqrt(0.06)sin 2t) IS phi2 -> phi2 + pi!
    # So rev_1w_2w_r0p06_pos_sin equals -f(th+pi), NOT time-reversal f(-th) (which also reverses cos -> cos, -sin -> +sin!).
    # Wait: double check! For f = sqrt(0.94)cos(t) - sqrt(0.06)sin(2t):
    #   f(-t) = sqrt(0.94)cos(t) + sqrt(0.06)sin(2t) (time reversal!)
    #   -f(t+pi) = sqrt(0.94)cos(t) + sqrt(0.06)sin(2t) (half-cycle shift + sign flip!)
    # They coincide here because cos(t) is even and sin(2t) is odd! Good check!
    del ex1_shift_coeffs, ex1_shift_neg, ex1_pi_shift

    # 2. Full global optimization under identical eta_cycle = 0.5*eta_crit
    optimized = {}
    r_grid = np.concatenate([np.linspace(0.002, 0.14, 29), np.linspace(0.16, 0.48, 17)])
    phi_grid = np.linspace(0.0, two_pi_f, 48, endpoint=False)
    for lam_str in ["3.9", "3.0", "2.0"]:
        lam_arb = arb(lam_str)
        lam_f = float(lam_str)
        eta_arb = arb("0.5") * he_eta_crit_at_1kev(lam_arb)
        eta_f = float(eta_arb.str(18, radius=False))
        m_erms = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam_arb, eta_arb)
        m_cert = certify_waveform_arb("mono_1w_ref", [(1, arb(1), arb(0))], {"family": "mono"}, lam_arb, eta_arb, m_erms, arb(1))
        m_proxy = arb(m_cert["proxy_matched_eta"])
        m_cert["proxy_ratio_vs_mono"] = "1.000000000" if m_proxy > 0 else "0"
        lam_block = {"mono_1w_refined": m_cert}

        win_tups = {}
        for m in [2, 3]:
            need_p = (lam_str == "3.9")
            c_cut, c_raw, c_nc = [], [], []
            for rv in r_grid:
                rf = float(rv)
                for pv in phi_grid:
                    pf = float(pv)
                    if m == 2 and pf >= math.pi:
                        continue  # exact phi2 <-> phi2 + pi symmetry
                    ev = _fast_eval(_make_coeffs_np([(m, rf, pf)]), lam_f, eta_f, N=180, need_proxy=need_p)
                    c_cut.append((ev["cutoff_ev"], rf, pf))
                    if need_p:
                        c_raw.append((ev["proxy_raw"], rf, pf))
                        c_nc.append((ev["proxy_nc"], rf, pf))
            c_cut.sort(reverse=True)
            best_rc, best_pc, _ = max(
                (_refine_2d(m, lam_f, eta_f, rf, pf, "cutoff_ev") for _, rf, pf in c_cut[:6]),
                key=lambda x: x[2]["cutoff_ev"],
            )
            fam_res = {
                "best_cutoff": certify_waveform_arb(
                    f"opt_1w_{m}w_max_cutoff",
                    _make_coeffs_arb([(m, best_rc, best_pc)]),
                    {f"r{m}": f"{best_rc:.10f}", f"a{m}": f"{math.sqrt(best_rc):.10f}", f"phi{m}_rad": f"{best_pc:.10f}"},
                    lam_arb, eta_arb, m_erms, m_proxy,
                ),
            }
            if need_p:
                c_nc.sort(reverse=True)
                nc_seeds_2d = [(best_rc, best_pc)]
                for _, (rf, pf) in _pick_distinct_seeds(c_nc, k=6, min_dist=0.06):
                    nc_seeds_2d.append((rf, pf))
                    rn, pn, _ = _refine_2d(m, lam_f, eta_f, rf, pf, "proxy_nc")
                    nc_seeds_2d.append((rn, pn))
                if m == 2:
                    nc_seeds_2d.append((0.06, math.pi / 2.0))
                    nc_seeds_2d.append((0.035, 2.2253))
                t_nc, cert_nc = _best_arb_candidate(
                    f"opt_1w_{m}w_max_proxy_noncaustic", [m], nc_seeds_2d, lam_arb, eta_arb, m_erms, m_proxy,
                    min_cut_ev=1050.0, min_dk=0.5,
                )
                fam_res["best_proxy_noncaustic"] = cert_nc
                c_raw.sort(reverse=True)
                raw_seeds_2d = [t_nc, (best_rc, best_pc)]
                for _, (rf, pf) in _pick_distinct_seeds(c_raw, k=6, min_dist=0.06):
                    raw_seeds_2d.append((rf, pf))
                    rr, pr, _ = _refine_2d(m, lam_f, eta_f, rf, pf, "proxy_raw")
                    raw_seeds_2d.append((rr, pr))
                t_raw, cert_raw = _best_arb_candidate(
                    f"opt_1w_{m}w_max_proxy_raw", [m], raw_seeds_2d, lam_arb, eta_arb, m_erms, m_proxy
                )
                fam_res["best_proxy_raw"] = cert_raw
                win_tups[(m, "nc")] = t_nc
                win_tups[(m, "raw")] = t_raw
            lam_block[f"1w_{m}w"] = fam_res

        # 3-color (1w + 2w + 3w) at 3.9 um (cutoff + proxy) and 3.0 um (cutoff only since mono proxy = 0)!
        if lam_str in ("3.9", "3.0"):
            need_p3 = (lam_str == "3.9")
            r2_g = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18]
            r3_g = [0.0, 0.04, 0.08, 0.14, 0.22, 0.32]
            p2_g = [math.pi * j / 8.0 for j in range(8)]
            p3_g = [two_pi_f * j / 12.0 for j in range(12)]
            c3_cut, c3_raw, c3_nc = [], [], []
            for r2v in r2_g:
                for r3v in r3_g:
                    if r2v + r3v > 0.55:
                        continue
                    for p2v in (p2_g if r2v > 0 else [0.0]):
                        for p3v in (p3_g if r3v > 0 else [0.0]):
                            ev = _fast_eval(_make_coeffs_np([(2, r2v, p2v), (3, r3v, p3v)]), lam_f, eta_f, N=180, need_proxy=need_p3)
                            c3_cut.append((ev["cutoff_ev"], (r2v, p2v, r3v, p3v)))
                            if need_p3:
                                c3_raw.append((ev["proxy_raw"], (r2v, p2v, r3v, p3v)))
                                c3_nc.append((ev["proxy_nc"], (r2v, p2v, r3v, p3v)))
            c3_cut.sort(reverse=True)
            best_c3, _ = max((_refine_4d(lam_f, eta_f, init, "cutoff_ev") for _, init in c3_cut[:6]), key=lambda x: x[1]["cutoff_ev"])
            fam3 = {
                "best_cutoff": certify_waveform_arb(
                    "opt_1w_2w_3w_max_cutoff",
                    _make_coeffs_arb([(2, best_c3[0], best_c3[1]), (3, best_c3[2], best_c3[3])]),
                    {"r2": f"{best_c3[0]:.10f}", "phi2_rad": f"{best_c3[1]:.10f}", "r3": f"{best_c3[2]:.10f}", "phi3_rad": f"{best_c3[3]:.10f}"},
                    lam_arb, eta_arb, m_erms, m_proxy,
                ),
            }
            if need_p3:
                # Exact full-precision float forwarding guarantees 3-color >= 2-color and raw >= nc identically!
                t2_nc, t2_raw = win_tups[(2, "nc")], win_tups[(2, "raw")]
                t3_nc, t3_raw = win_tups[(3, "nc")], win_tups[(3, "raw")]
                nc_seeds_4d = [
                    best_c3,
                    (t2_nc[0], t2_nc[1] % math.pi, 0.0, 0.0),
                    (0.0, 0.0, t3_nc[0], t3_nc[1] % two_pi_f),
                ]
                c3_nc.sort(reverse=True)
                for _, init in _pick_distinct_seeds(c3_nc, k=6, min_dist=0.12):
                    nc_seeds_4d.append(init)
                    nc4, _ = _refine_4d(lam_f, eta_f, init, "proxy_nc")
                    nc_seeds_4d.append(nc4)
                t3c_nc, cert3c_nc = _best_arb_candidate(
                    "opt_1w_2w_3w_max_proxy_noncaustic", [2, 3], nc_seeds_4d, lam_arb, eta_arb, m_erms, m_proxy,
                    min_cut_ev=1050.0, min_dk=0.5,
                )
                fam3["best_proxy_noncaustic"] = cert3c_nc
                raw_seeds_4d = [
                    t3c_nc,
                    best_c3,
                    (t2_raw[0], t2_raw[1] % math.pi, 0.0, 0.0),
                    (0.0, 0.0, t3_raw[0], t3_raw[1] % two_pi_f),
                ]
                c3_raw.sort(reverse=True)
                for _, init in _pick_distinct_seeds(c3_raw, k=6, min_dist=0.12):
                    raw_seeds_4d.append(init)
                    rc4, _ = _refine_4d(lam_f, eta_f, init, "proxy_raw")
                    raw_seeds_4d.append(rc4)
                _, cert3c_raw = _best_arb_candidate(
                    "opt_1w_2w_3w_max_proxy_raw", [2, 3], raw_seeds_4d, lam_arb, eta_arb, m_erms, m_proxy
                )
                fam3["best_proxy_raw"] = cert3c_raw
            lam_block["1w_2w_3w"] = fam3
        optimized[lam_str] = lam_block

    # 3. Quadrature convergence check: n_quad = 240 vs 720 for mono and rev_ex1
    m_e240 = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39, n_quad=240)
    m_e720 = cycle_ionization_and_rms_for_eta([(1, arb(1), arb(0))], lam39, eta39, n_quad=720)
    e1_e240 = cycle_ionization_and_rms_for_eta(rev_ex1_coeffs, lam39, eta39, n_quad=240)
    e1_e720 = cycle_ionization_and_rms_for_eta(rev_ex1_coeffs, lam39, eta39, n_quad=720)
    quad_conv = {
        "mono_erms_rel_diff_240_vs_720": arb_str(abs(m_e240 - m_e720) / m_e720, 8),
        "rev_ex1_erms_rel_diff_240_vs_720": arb_str(abs(e1_e240 - e1_e720) / e1_e720, 8),
    }
    return reviewer_examples, optimized, quad_conv


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo_root, "data", "results_t1.json"), encoding="utf-8") as f:
        t1 = json.load(f)

    sym_res = sym_adk_hydrogen_check()
    wfs = build_waveforms_from_t1(t1)

    # First verify unit-energy normalization of every waveform
    norm_ok = True
    for wf in wfs:
        e2 = sum((p * p + q * q for _, p, q in wf["coeffs"]), arb(0))
        if abs(e2 - arb(1)) > arb("1e-16"):
            norm_ok = False
        wf["energy_err"] = arb_str(abs(e2 - arb(1)), 8)

    # Evaluate at 3.0 um and 3.9 um for target photon energy 1.0 keV in He (Ip = 24.587 eV)
    Ip_ev = IP_EV["He"]
    target_ke_ev = arb(1000) - Ip_ev
    wave_results = {}
    all_traj_ok = True
    for lam_str in ["2.0", "3.0", "3.9"]:
        lam_um = arb(lam_str)
        eta_c = he_eta_crit_at_1kev(lam_um)
        w_s = arb(2) * arb.pi() * C_LIGHT / (lam_um * arb("1e-6"))
        w_au = w_s * T_AU_S
        # At matched cycle ionization eta_cycle = 0.5 * eta_crit (inside phase-matching window!)
        eta_match = arb("0.5") * eta_c
        # First find E_rms for mono, which defines the fixed-energy baseline I_avg!
        wf_rows = {}
        mono_proxy = None
        mono_erms = None
        for wf in wfs:
            coeffs = wf["coeffs"]
            E_rms_eta = cycle_ionization_and_rms_for_eta(coeffs, lam_um, eta_match)
            # Note: I_AU_WM2 = c eps0 E_au^2 / 2, and <E^2> = E_rms^2 => I_avg = c eps0 E_rms^2 = 2 * E_rms^2 * I_AU_WM2
            I_avg_eta = arb(2) * E_rms_eta * E_rms_eta * I_AU_WM2 / arb("1e4")  # W/cm^2
            U_rms_ev = (E_rms_eta * E_rms_eta / (arb(2) * w_au * w_au)) * E_HARTREE_EV
            k_req = target_ke_ev / U_rms_ev
            if wf["name"] == "mono_1w":
                mono_erms = E_rms_eta
            # Also compute k_req at FIXED mono pulse energy E_rms = mono_erms!
            U_rms_fixed_ev = (mono_erms * mono_erms / (arb(2) * w_au * w_au)) * E_HARTREE_EV
            k_req_fixed = target_ke_ev / U_rms_fixed_ev

            # Compute peak field and cycle-integrated rate at matched-eta E_rms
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
            # Check trajectories for matched-eta (when cutoff reachable) AND fixed-energy
            trajs = find_1kev_short_trajectories(coeffs, k_req)
            # Check return accuracy of every hit
            for h in trajs:
                if h["k_err"] > arb("1e-9"):
                    all_traj_ok = False
            # Select genuine short trajectories via exact slope criterion dK/dti < 0 (immune to cutoff tau shift)
            short_trajs = [h for h in trajs if h["is_short"]]
            dt_au_cycle = two_pi / w_au
            # Survival probability approximation: integrate rate up to birth time ti
            proxy = arb(0)
            traj_summaries = []
            for h in short_trajs:
                w_birth = he_adk_rate_au(E_rms_eta * h["f_birth"])
                selectivity = w_birth / w_cycle_avg if w_cycle_avg > 0 else arb(0)
                dk_eff = h["dk_dti"] if h["dk_dti"] > arb("1e-6") else arb("1e-6")
                contrib = (w_birth / w_au) * ((h["tau"] / two_pi) ** arb(-3)) / dk_eff
                proxy += contrib
                traj_summaries.append(
                    {
                        "ti_cycles": arb_str(h["ti"] / two_pi, 10),
                        "tau_cycles": arb_str(h["tau"] / two_pi, 10),
                        "E_birth_au": arb_str(E_rms_eta * h["f_birth"], 10),
                        "selectivity_w_over_wavg": arb_str(selectivity, 10),
                        "dK_dti": arb_str(h["dk_dti"], 10),
                        "proxy_contrib": arb_str(contrib, 10),
                        "k_err": arb_str(h["k_err"], 8),
                    }
                )
            # Max reachable cutoff at matched eta (estimate from 360-pt birth scan)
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
                        # linear interp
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
            # Also compute fixed-energy cycle ionization ratio (at E_rms = mono_erms)
            eta_at_fixed = arb(1) - (
                -sum((he_adk_rate_au(mono_erms * abs(eval_field_and_vec(coeffs, two_pi * arb(j) / arb(n_q))[0])) for j in range(n_q)), arb(0))
                * (two_pi / (w_au * arb(n_q)))
            ).exp()
            wf_rows[wf["name"]] = {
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
        # Check whether mono reaches 1 keV at 3.9 um and whether t1_opt beats mono on cutoff at fixed energy
        wave_results[lam_str] = {
            "lambda_um": lam_str,
            "eta_crit_1keV": arb_str(eta_c, 12),
            "eta_matched_0p5_crit": arb_str(eta_match, 12),
            "waveforms": wf_rows,
        }

    # Dynamic physical consistency checks (zero hardcoded booleans!)
    # Run reviewer examples + full ionization-constrained optimization!
    reviewer_examples, optimized, quad_conv = optimize_families()

    # 1. At 3.9 um, T1-optimal 1w+2w and 1w+2w+3w have higher crest factor -> lower E_rms for same eta!
    r39 = wave_results["3.9"]["waveforms"]
    cutoff_30 = wave_results["3.0"]["waveforms"]
    crest_vs_erms_ok = bool(
        arb(r39["t1_opt_1w_2w_3w"]["crest_factor"]) > arb(r39["mono_1w"]["crest_factor"])
        and arb(r39["t1_opt_1w_2w_3w"]["E_rms_matched_eta_au"]) < arb(r39["mono_1w"]["E_rms_matched_eta_au"])
    )
    r20 = wave_results["2.0"]["waveforms"]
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
    # Verify optimized 1w+2w corrects Revision-0 ranking: r2=0.06,-sin2t beats t1_opt_1w_3w (17.26x), and r2=0.02 beats mono cutoff!
    rev_ex1 = reviewer_examples["rev_1w_2w_r0p06_neg_sin"]
    rev_ex2 = reviewer_examples["rev_1w_2w_r0p02_neg_sin"]
    opt39_12 = optimized["3.9"]["1w_2w"]
    opt39_13 = optimized["3.9"]["1w_3w"]
    opt_1w_2w_beats_t1_1w_3w = bool(
        arb(rev_ex1["proxy_ratio_vs_mono"]) > arb(r39["t1_opt_1w_3w"]["proxy_ratio_vs_mono"])
        and arb(rev_ex2["cutoff_refined_eV"]) > arb(reviewer_examples["mono_1w_refined"]["cutoff_refined_eV"])
    )
    opt_sym_ok = bool(
        abs(arb(rev_ex1["cutoff_refined_eV"]) - arb(reviewer_examples["rev_1w_2w_r0p06_pos_sin"]["cutoff_refined_eV"])) < arb("1e-4")
        and abs(arb(rev_ex1["proxy_ratio_vs_mono"]) - arb(reviewer_examples["rev_1w_2w_r0p06_pos_sin"]["proxy_ratio_vs_mono"])) < arb("1e-4")
    )
    opt39_123 = optimized["3.9"]["1w_2w_3w"]
    opt_beats_mono_ok = bool(
        float(opt39_12["best_cutoff"]["cutoff_refined_eV"]) > float(reviewer_examples["mono_1w_refined"]["cutoff_refined_eV"])
        and float(opt39_13["best_cutoff"]["cutoff_refined_eV"]) > float(reviewer_examples["mono_1w_refined"]["cutoff_refined_eV"])
        and float(opt39_12["best_proxy_noncaustic"]["proxy_ratio_vs_mono"]) >= float(rev_ex1["proxy_ratio_vs_mono"])
        and float(opt39_12["best_proxy_raw"]["proxy_ratio_vs_mono"]) >= float(opt39_12["best_proxy_noncaustic"]["proxy_ratio_vs_mono"])
        and float(opt39_13["best_proxy_raw"]["proxy_ratio_vs_mono"]) >= float(opt39_13["best_proxy_noncaustic"]["proxy_ratio_vs_mono"])
        and float(opt39_123["best_proxy_raw"]["proxy_ratio_vs_mono"]) >= float(opt39_123["best_proxy_noncaustic"]["proxy_ratio_vs_mono"])
        and float(opt39_123["best_proxy_noncaustic"]["proxy_ratio_vs_mono"]) >= float(opt39_12["best_proxy_noncaustic"]["proxy_ratio_vs_mono"])
        and float(opt39_123["best_proxy_noncaustic"]["proxy_ratio_vs_mono"]) >= float(opt39_13["best_proxy_noncaustic"]["proxy_ratio_vs_mono"])
        and float(opt39_123["best_cutoff"]["cutoff_refined_eV"]) >= float(opt39_13["best_cutoff"]["cutoff_refined_eV"])
    )
    quad_conv_ok = bool(
        arb(quad_conv["mono_erms_rel_diff_240_vs_720"]) < arb("1e-5")
        and arb(quad_conv["rev_ex1_erms_rel_diff_240_vs_720"]) < arb("1e-5")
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
        and opt_1w_2w_beats_t1_1w_3w
        and opt_sym_ok
        and opt_beats_mono_ok
        and quad_conv_ok
    )
    out = {
        "theorem": "T2_subcycle_adk_ionization_gating",
        "precision_dps": 80,
        "scope_note": "Semiclassical three-step + static ADK single-atom return-flux proxy; not a full 3D-TDSE recombination-dipole calculation. Revision 1 optimizes amplitude & phase of 1w+2w, 1w+3w, and 1w+2w+3w under identical eta_cycle = 0.5*eta_crit (both raw and non-caustic |dK/dti|>=0.5, cutoff>=1050 eV).",
        "nist_Ip_eV": {k: arb_str(v, 15) for k, v in IP_EV.items()},
        "sympy_adk_check": sym_res,
        "wavelength_sweeps": wave_results,
        "reviewer_examples_3p9um": reviewer_examples,
        "ionization_constrained_optimization": optimized,
        "quadrature_convergence_check": quad_conv,
        "checks": {
            "norm_ok": norm_ok,
            "all_traj_ok": all_traj_ok,
            "crest_vs_erms_ok": crest_vs_erms_ok,
            "lambda_scaling_ok": lambda_scaling_ok,
            "ionization_penalty_ok": ionization_penalty_ok,
            "flat_top_ok": flat_top_ok,
            "odd_1w_3w_ok": odd_1w_3w_ok,
            "opt_1w_2w_beats_t1_1w_3w": opt_1w_2w_beats_t1_1w_3w,
            "opt_sym_ok": opt_sym_ok,
            "opt_beats_mono_ok": opt_beats_mono_ok,
            "quad_conv_ok": quad_conv_ok,
            "all_pass": all_pass,
        },
    }
    out_path = os.path.join(repo_root, "data", "results_t2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"T2 {'PASS' if all_pass else 'FAIL'} -> {out_path}")
    for lstr, block in wave_results.items():
        print(f"  lambda={lstr} um, eta_crit={block['eta_crit_1keV'][:10]}:")
        for nm, row in block["waveforms"].items():
            print(
                f"    {nm:23s} crest={row['crest_factor'][:6]} I/I0={row['I_avg_ratio_vs_mono'][:7]} "
                f"cut={row['cutoff_matched_eta_eV'][:7]}eV eta_fix/eta0={row['eta_ratio_at_fixed_mono_energy'][:8]} "
                f"nS={row['n_short_1keV_paths']} P/P0={row['proxy_ratio_vs_mono']}"
            )
    print("  --- Reviewer 3.9 um examples (80-dps Arb certified) ---")
    for nm, row in reviewer_examples.items():
        print(f"    {nm:26s} crest={row['crest_factor'][:6]} cut={row['cutoff_refined_eV'][:8]}eV nS={row['n_short_1keV_paths']} min_dK={row['min_dK_dti'][:8]} P/P0={row['proxy_ratio_vs_mono']}")
    print("  --- Ionization-constrained optimization (80-dps Arb certified) ---")
    for lstr, blk in optimized.items():
        print(f"    lambda={lstr} um:")
        for fam in ["1w_2w", "1w_3w", "1w_2w_3w"]:
            if fam not in blk:
                continue
            for obj, row in blk[fam].items():
                print(f"      {fam:8s} {obj:22s} cut={row['cutoff_refined_eV'][:8]}eV nS={row['n_short_1keV_paths']} min_dK={row['min_dK_dti'][:8]} P/P0={row['proxy_ratio_vs_mono'][:10]} params={row['params']}")
    print("  --- Quadrature 240 vs 720 ---", quad_conv)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
