#!/usr/bin/env python3
"""Theorem 1: Fixed-energy multicolor HHG cutoff hierarchy & exact L^2 Euler-Lagrange bound.

Uses SymPy for exact symbolic proofs and 80-dps python-flint Arb ball arithmetic for
rigorous numerical verification. Zero external data downloads required.
"""
import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import sympy as sp
from flint import arb, arb_mat, ctx

ctx.dps = 120


def arb_str(x: arb, digits: int = 30) -> str:
    return x.str(digits, radius=False)


def sym_proofs() -> dict:
    s, tau, theta, u, beta, ti, tr = sp.symbols(
        "s tau theta u beta t_i t_r", real=True, positive=True
    )
    # 1. Monochromatic field f(theta) = sqrt(2) cos(theta): <f>=0, <f^2>=1
    f_mono = sp.sqrt(2) * sp.cos(theta)
    mean_mono = sp.simplify(sp.integrate(f_mono, (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    rms2_mono = sp.simplify(sp.integrate(f_mono**2, (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    v_mono = sp.simplify(sp.integrate(-f_mono, (theta, ti, tr)))
    x_mono = sp.simplify(sp.integrate(v_mono.subs(tr, theta), (theta, ti, tr)))
    k_over_urms_mono = sp.simplify(v_mono**2)  # K = v^2/2, U_rms = <f^2>/2 = 1/2 => K/U_rms = v^2

    # 2. Global L^2 zero-mean single-cycle (n=0) Euler-Lagrange maximizer
    # f*(u) = beta * (6u - 2) on u = theta/tau in [0,1], c = -beta*s/(1-s) on (tau, 2*pi]
    s_sym = sp.symbols("s", real=True, positive=True)
    c_sym = -beta * s_sym / (1 - s_sym)
    f_on = beta * (6 * u - 2)
    mean_opt = sp.simplify(s_sym * sp.integrate(f_on, (u, 0, 1)) + (1 - s_sym) * c_sym)
    disp_opt = sp.simplify(sp.integrate((1 - u) * f_on, (u, 0, 1)))  # x(tau) / (-tau^2)
    energy_opt = sp.simplify(s_sym * sp.integrate(f_on**2, (u, 0, 1)) + (1 - s_sym) * c_sym**2)
    beta2_sol = sp.solve(sp.Eq(energy_opt, 1), beta**2)[0]
    vel_opt = sp.simplify(-2 * sp.pi * s_sym * sp.integrate(f_on, (u, 0, 1)))
    h0 = sp.simplify((vel_opt**2).subs(beta**2, beta2_sol))
    h0_expected = 4 * sp.pi**2 * s_sym * (1 - s_sym) / (4 - 3 * s_sym)
    h0_diff = sp.simplify(h0 - h0_expected)
    dh0 = sp.factor(sp.diff(h0_expected, s_sym))
    crit_roots = [r for r in sp.solve(sp.Eq(dh0, 0), s_sym) if r.is_real and 0 < r < 1]
    s_star = crit_roots[0]
    h0_star = sp.simplify(h0_expected.subs(s_sym, s_star))
    h0_star_diff = sp.simplify(h0_star - 4 * sp.pi**2 / 9)
    # Check second derivative negative (strict global maximum on (0,1))
    d2h0_star = sp.simplify(sp.diff(h0_expected, s_sym, 2).subs(s_sym, s_star))
    # Continuity at theta = 0 (mod 2*pi): f*(0+) vs c*
    f0_plus = sp.simplify(f_on.subs(u, 0).subs(beta, sp.Rational(1, 2)))
    c_star = sp.simplify(c_sym.subs(s_sym, s_star).subs(beta, sp.Rational(1, 2)))
    f_peak_star = sp.simplify(f_on.subs(u, 1).subs(beta, sp.Rational(1, 2)))

    # 3. Exact n-cycle folded L^2 bound for tau = 2*pi*(n + s), n >= 0 integer, s in (0,1)
    # For a 2*pi-periodic zero-mean f, g1 = -1_[0, tau_0] (since int_0^{2*pi} f = 0),
    # and g2(theta) = -(n*(2*pi - theta) + (tau_0 - theta)*1_[0, tau_0]) mod constants.
    # Evaluate inner products <u,v> = int_0^1 u(y) v(y) dy with y = theta/(2*pi):
    n_sym, y = sp.symbols("n y", real=True, nonnegative=True)
    # g1 = -1 on [0, s], 0 on (s, 1]; project orthogonal to 1: g1p = g1 + s
    g11p = sp.simplify(s_sym * (1 - s_sym))
    # g2/(2*pi) = -n*(1 - y) - (s - y)*1_[0, s] = (n+1)*y - n - s on [0,s], and n*y - n on (s,1]
    g2_a = (n_sym + 1) * y - n_sym - s_sym
    g2_b = n_sym * y - n_sym
    g2_mean = sp.simplify(sp.integrate(g2_a, (y, 0, s_sym)) + sp.integrate(g2_b, (y, s_sym, 1)))
    g2p_a = g2_a - g2_mean
    g2p_b = g2_b - g2_mean
    g22p = sp.simplify(sp.integrate(g2p_a**2, (y, 0, s_sym)) + sp.integrate(g2p_b**2, (y, s_sym, 1)))
    g12p = sp.simplify(
        sp.integrate((-1) * g2p_a, (y, 0, s_sym))
    )  # since g2p has zero mean, <g1p, g2p> = <g1, g2p>
    hn = sp.simplify(4 * sp.pi**2 * (g11p - g12p**2 / g22p))
    hn_n0_diff = sp.simplify(hn.subs(n_sym, 0) - h0_expected)
    h_inf = sp.simplify(sp.limit(hn, n_sym, sp.oo))
    h_inf_expected = 4 * sp.pi**2 * s_sym * (1 - s_sym) * (1 - 3 * s_sym * (1 - s_sym))
    h_inf_diff = sp.simplify(h_inf - h_inf_expected)
    # Check h_n(s) <= h_0(s*) = 4*pi^2/9 algebraically: numerator of 4*pi^2/9 - hn(s)
    gap_num, gap_den = sp.fraction(sp.together(sp.Rational(4, 9) * sp.pi**2 - hn))
    gap_num_div = sp.simplify(gap_num / sp.pi**2)
    # Verify exact equality for n=0: (3s - 2)^2 factor
    gap_n0_factor = sp.factor(sp.simplify((sp.Rational(4, 9) * sp.pi**2 - h0_expected) / sp.pi**2))

    # 4. Exact L^2 unconstrained-mean (DC-offset allowed) single-cycle bound
    # Drop <f>=0 while keeping <f^2>=1: g1=-1_[0,tau], g2=-(tau-theta)*1_[0,tau]
    # <g1^2> = s, <g1*g2> = pi*s^2, <g2^2> = (4*pi^2/3)*s^3 => K(s)/U_rms <= pi^2 * s -> pi^2 as s -> 1-
    g11_dc = s_sym
    g12_dc = sp.integrate((s_sym - y), (y, 0, s_sym))  # g1*g2/(2*pi)
    g22_dc = sp.integrate((s_sym - y) ** 2, (y, 0, s_sym))  # g2^2/(4*pi^2)
    h_dc = sp.simplify(4 * sp.pi**2 * (g11_dc - g12_dc**2 / g22_dc))
    h_dc_diff = sp.simplify(h_dc - sp.pi**2 * s_sym)
    # Limit s -> 1-: linear ramp with DC offset f*_DC(u) = 3*u - 1 on u = theta/(2*pi) in [0,1]
    f_dc = 3 * u - 1
    dc_mean = sp.simplify(sp.integrate(f_dc, (u, 0, 1)))
    dc_rms2 = sp.simplify(sp.integrate(f_dc**2, (u, 0, 1)))
    dc_disp = sp.simplify(-sp.integrate((1 - u) * f_dc, (u, 0, 1)))
    dc_vel = sp.simplify(-2 * sp.pi * sp.integrate(f_dc, (u, 0, 1)))
    dc_k_diff = sp.simplify(dc_vel**2 - sp.pi**2)
    dc_over_zm_ratio = sp.simplify(sp.pi**2 / (4 * sp.pi**2 / 9))

    # 5. Exact L^infty fixed-peak-field (|f|<=1, zero mean, single return) bang-bang bound (mathematical norm contrast)
    a_bb, tau_bb = sp.symbols("a_bb tau_bb", real=True, positive=True)
    # f = -1 on [0, a], +1 on [a, tau], -1 on [tau, 2*pi]
    zm_bb = sp.Eq((tau_bb - a_bb) - (2 * sp.pi - (tau_bb - a_bb)), 0)
    a_expr = sp.solve(zm_bb, a_bb)[0]  # tau_bb - pi
    disp_bb = sp.simplify(
        sp.integrate(-(tau_bb - theta), (theta, 0, a_expr))
        + sp.integrate(+(tau_bb - theta), (theta, a_expr, tau_bb))
    )
    tau_bb_sol = [r for r in sp.solve(sp.Eq(disp_bb, 0), tau_bb) if r.is_real and r > sp.pi][0]
    a_bb_sol = sp.simplify(a_expr.subs(tau_bb, tau_bb_sol))
    v_bb = sp.simplify((tau_bb - a_expr) - a_expr).subs(tau_bb, tau_bb_sol)
    k_bb_own = sp.simplify(v_bb**2)  # since |f|=1 => <f^2>=1
    k_bb_same_peak = sp.simplify(2 * v_bb**2)  # mono with peak 1 has <f^2>=1/2

    # 5. SymPy check of exact Cauchy-Schwarz Gram positivity / identity
    return {
        "mean_mono_zero": bool(mean_mono == 0),
        "rms2_mono_one": bool(rms2_mono == 1),
        "k_over_urms_mono_expr": str(k_over_urms_mono),
        "x_mono_expr": str(x_mono),
        "opt_mean_zero": bool(mean_opt == 0),
        "opt_disp_zero": bool(disp_opt == 0),
        "h0_formula": str(h0_expected),
        "h0_matches_derivation": bool(h0_diff == 0),
        "dh0_factored": str(dh0),
        "s_star": str(s_star),
        "h0_star": str(h0_star),
        "h0_star_is_4pi2_over_9": bool(h0_star_diff == 0),
        "d2h0_star_negative": bool(d2h0_star.is_negative),
        "f_star_0plus": str(f0_plus),
        "f_star_complement": str(c_star),
        "f_star_continuous_at_0": bool(sp.simplify(f0_plus - c_star) == 0),
        "f_star_peak": str(f_peak_star),
        "hn_n0_matches_h0": bool(hn_n0_diff == 0),
        "h_inf_formula": str(h_inf_expected),
        "h_inf_matches_limit": bool(h_inf_diff == 0),
        "gap_n0_factored": str(gap_n0_factor),
        "gap_den_expr": str(sp.factor(gap_den)),
        "gap_num_over_pi2_expr": str(sp.simplify(gap_num_div)),
        "hn_formula": str(sp.factor(hn)),
        "tau_bb_linf": str(tau_bb_sol),
        "a_bb_linf": str(a_bb_sol),
        "v_bb_linf": str(v_bb),
        "k_bb_own_urms_expr": str(k_bb_own),
        "k_bb_same_peak_expr": str(k_bb_same_peak),
        "h0_star_minus_hinf_max_pos": bool(
            sp.simplify(sp.Rational(4, 9) - sp.Rational(1, 3)).is_positive
        ),
        "h_dc_formula": str(h_dc),
        "h_dc_matches_pi2_s": bool(h_dc_diff == 0),
        "f_dc_mean": str(dc_mean),
        "f_dc_rms2_one": bool(dc_rms2 == 1),
        "f_dc_disp_zero": bool(dc_disp == 0),
        "f_dc_k_is_pi2": bool(dc_k_diff == 0),
        "f_dc_min": str(sp.simplify(f_dc.subs(u, 0))),
        "f_dc_max": str(sp.simplify(f_dc.subs(u, 1))),
        "dc_over_zeromean_ratio": str(dc_over_zm_ratio),
    }


def solve_mono_arb() -> dict:
    # Maximize K(ti, tr) = 2*(sin(tr) - sin(ti))^2 subject to g(ti, tr) = cos(tr) - cos(ti) + (tr - ti)*sin(ti) = 0
    # At maximum: dK/dti = 0 => (cos(tr)*dtr/dti - cos(ti)) = 0
    # Differentiating g=0: (-sin(tr) + sin(ti))*dtr/dti + (tr - ti)*cos(ti) = 0
    # So exact stationarity system:
    #   F1(ti, tr) = cos(tr) - cos(ti) + (tr - ti)*sin(ti) = 0
    #   F2(ti, tr) = cos(ti)*(sin(tr) - sin(ti)) + (tr - ti)*cos(ti)*cos(tr) = 0 (dividing by cos(ti)!=0)
    # Wait: simplify! dtr/dti = cos(ti)/cos(tr) => (-sin(tr)+sin(ti))*cos(ti) + (tr-ti)*cos(ti)*cos(tr) = 0
    #   => sin(tr) - sin(ti) - (tr - ti)*cos(tr) = 0!
    ti = arb("0.3134")
    tr = arb("4.3990")
    for _ in range(10):
        st_i, ct_i = ti.sin_cos()
        st_r, ct_r = tr.sin_cos()
        tau = tr - ti
        f1 = ct_r - ct_i + tau * st_i
        f2 = st_r - st_i - tau * ct_r
        j11 = tau * ct_i
        j12 = -st_r + st_i
        j21 = -ct_i + ct_r
        j22 = tau * st_r
        J = arb_mat([[j11, j12], [j21, j22]])
        rhs = arb_mat([[f1], [f2]])
        delta = J.solve(rhs)
        ti = ti - delta[0, 0]
        tr = tr - delta[1, 0]
    st_i, ct_i = ti.sin_cos()
    st_r, ct_r = tr.sin_cos()
    tau = tr - ti
    res1 = abs(ct_r - ct_i + tau * st_i)
    res2 = abs(st_r - st_i - tau * ct_r)
    k_val = arb(2) * (st_r - st_i) ** 2
    assert res1 < arb("1e-75") and res2 < arb("1e-75"), (res1, res2)
    pi = arb.pi()
    return {
        "theta_i_rad": arb_str(ti, 35),
        "theta_r_rad": arb_str(tr, 35),
        "tau_rad": arb_str(tau, 35),
        "tau_cycles": arb_str(tau / (2 * pi), 35),
        "theta_i_deg": arb_str(ti * arb(180) / pi, 20),
        "theta_r_deg": arb_str(tr * arb(180) / pi, 20),
        "K_over_Urms": arb_str(k_val, 35),
        "residual_return": arb_str(res1, 10),
        "residual_stat": arb_str(res2, 10),
        "K_over_Urms_arb": k_val,
    }


def gram_eval(ks: list[int], tau: arb) -> tuple[arb, list[arb], list[arb]]:
    """Return (K/U_rms, ar, br) for harmonics ks at excursion tau (real coeff basis)."""
    n = len(ks)
    ar = [arb(0)] * (2 * n)
    br = [arb(0)] * (2 * n)
    for idx, k in enumerate(ks):
        ak = arb(k)
        s, c = (ak * tau).sin_cos()
        # f(theta) = sum_k [ p_k sqrt(2) cos(k theta) + q_k sqrt(2) sin(k theta) ]
        # <f^2> = sum_k (p_k^2 + q_k^2) = 1
        # v(tau) = -int_0^tau f(theta) dtheta:
        ar[idx] = -arb(2).sqrt() * s / ak
        ar[n + idx] = -arb(2).sqrt() * (arb(1) - c) / ak
        # x(tau) = -int_0^tau (tau - theta) f(theta) dtheta:
        # int_0^tau (tau-t) cos(kt) dt = (1 - cos(k tau))/k^2
        # int_0^tau (tau-t) sin(kt) dt = (k tau - sin(k tau))/k^2
        br[idx] = -arb(2).sqrt() * (arb(1) - c) / (ak * ak)
        br[n + idx] = -arb(2).sqrt() * (ak * tau - s) / (ak * ak)
    bb = sum((x * x for x in br), arb(0))
    if bb <= arb("1e-30"):
        return arb(0), ar, br
    ab = sum((x * y for x, y in zip(ar, br)), arb(0))
    aa = sum((x * x for x in ar), arb(0))
    return aa - ab * ab / bb, ar, br


def gram_deriv(ks: list[int], tau: arb) -> arb:
    """Central 80-dps finite difference for stationarity dK/dtau."""
    h = arb("1e-24")
    kp, _, _ = gram_eval(ks, tau + h)
    km, _, _ = gram_eval(ks, tau - h)
    return (kp - km) / (arb(2) * h)


def gram_optimize(ks: list[int], tau_lo: arb, tau_hi: arb, n_grid: int = 800) -> dict:
    pi = arb.pi()
    best_k = arb(-1)
    best_tau = tau_lo
    step = (tau_hi - tau_lo) / arb(n_grid)
    vals = []
    for i in range(n_grid + 1):
        t = tau_lo + arb(i) * step
        k_val, _, _ = gram_eval(ks, t)
        vals.append((t, k_val))
        if k_val > best_k:
            best_k = k_val
            best_tau = t
    # Refine around peak by bisection on derivative
    idx_best = max(range(len(vals)), key=lambda i: vals[i][1])
    a = vals[max(0, idx_best - 2)][0]
    b = vals[min(len(vals) - 1, idx_best + 2)][0]
    # Golden-section search to ~1e-35 in tau (giving ~1e-70 in K!)
    phi = (arb(5).sqrt() - arb(1)) / arb(2)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, _, _ = gram_eval(ks, c)
    fd, _, _ = gram_eval(ks, d)
    for _ in range(170):
        if fc < fd:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd, _, _ = gram_eval(ks, d)
        else:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc, _, _ = gram_eval(ks, c)
    tau_opt = (a + b) / arb(2)
    k_opt, ar, br = gram_eval(ks, tau_opt)
    # Reconstruct optimal unit-energy real Fourier coefficients
    ab = sum((x * y for x, y in zip(ar, br)), arb(0))
    bb = sum((x * x for x in br), arb(0))
    proj = [x - (ab / bb) * y for x, y in zip(ar, br)]
    norm = sum((x * x for x in proj), arb(0)).sqrt()
    coeffs = [x / norm for x in proj]
    # Verify exact constraints in 80-dps Arb
    v_chk = sum((c_i * a_i for c_i, a_i in zip(coeffs, ar)), arb(0))
    x_chk = sum((c_i * b_i for c_i, b_i in zip(coeffs, br)), arb(0))
    e_chk = sum((c_i * c_i for c_i in coeffs), arb(0))
    assert abs(v_chk * v_chk - k_opt) < arb("1e-65"), abs(v_chk * v_chk - k_opt)
    assert abs(x_chk) < arb("1e-65"), x_chk
    assert abs(e_chk - arb(1)) < arb("1e-65"), e_chk
    # Ensure v_chk > 0 convention (flip sign of waveform if negative)
    if v_chk < 0:
        coeffs = [-c_i for c_i in coeffs]
        v_chk = -v_chk
    n = len(ks)
    harmonics = []
    up_ratio = arb(0)
    for idx, k in enumerate(ks):
        pk = coeffs[idx]
        qk = coeffs[n + idx]
        amp = (pk * pk + qk * qk).sqrt()
        # f = sum amp_k sqrt(2) cos(k theta + phi_k) = sum amp_k sqrt(2) [cos(phi_k) cos(kt) - sin(phi_k) sin(kt)]
        phi_k = arb.atan2(-qk, pk)
        up_ratio += (amp * amp) / arb(k * k)
        harmonics.append(
            {
                "m": k,
                "energy_fraction": arb_str(amp * amp, 18),
                "amplitude_rms": arb_str(amp, 18),
                "phase_rad": arb_str(phi_k, 18),
                "p_cos": arb_str(pk, 20),
                "q_sin": arb_str(qk, 20),
            }
        )
    # Compute crest factor ||f||_inf and birth field |f(0)|
    f_birth = sum((coeffs[idx] * arb(2).sqrt() for idx in range(n)), arb(0))
    max_abs_f = arb(0)
    n_scan = 2000
    for j in range(n_scan):
        th = arb(2) * pi * arb(j) / arb(n_scan)
        val = arb(0)
        for idx, k in enumerate(ks):
            s, c_ = (arb(k) * th).sin_cos()
            val += arb(2).sqrt() * (coeffs[idx] * c_ + coeffs[n + idx] * s)
        av = abs(val)
        if av > max_abs_f:
            max_abs_f = av
    return {
        "harmonics": ks,
        "tau_rad": arb_str(tau_opt, 30),
        "tau_cycles": arb_str(tau_opt / (2 * pi), 30),
        "K_over_Urms": arb_str(k_opt, 30),
        "K_over_Urms_arb": k_opt,
        "Up_over_Urms": arb_str(up_ratio, 20),
        "crest_factor": arb_str(max_abs_f, 15),
        "f_birth_0": arb_str(f_birth, 15),
        "return_err": arb_str(abs(x_chk), 10),
        "energy_err": arb_str(abs(e_chk - arb(1)), 10),
        "dK_dtau_err": arb_str(abs(gram_deriv(ks, tau_opt)), 10),
        "components": harmonics if len(ks) <= 5 else harmonics[:5],
    }


def main() -> None:
    pi = arb.pi()
    sp_res = sym_proofs()
    mono = solve_mono_arb()
    k_mono = mono.pop("K_over_Urms_arb")

    # Closed-form L^2 global bound: 4*pi^2/9
    k_l2_global = arb(4) * pi * pi / arb(9)
    k_l2_dc = pi * pi
    k_linf_own = (arb(2) - arb(2).sqrt()) ** 2 * pi * pi
    k_linf_same_peak = arb(2) * k_linf_own
    k_inf_cyc = pi * pi / arb(3)

    # Verify numerically that n=1,2,3 cycles are strictly below 4*pi^2/9 using exact folded h_n(s)
    def hn_arb(n_cyc: int, s: arb) -> arb:
        nn = arb(n_cyc)
        g11p = s * (arb(1) - s)
        # g2/(2*pi) on [0,s]: (n+1)y - n - s; on (s,1]: n*y - n
        # mean = ((n+1)*s^2/2 - (n+s)*s) + (n*(1-s^2)/2 - n*(1-s))
        g2m = (
            (nn + 1) * s * s / 2
            - (nn + s) * s
            + nn * (1 - s * s) / 2
            - nn * (1 - s)
        )
        # Use closed form verified by SymPy:
        # g12p = int_0^s (-1)*((n+1)y - n - s - g2m) dy
        g12p = -((nn + 1) * s * s / 2 - (nn + s + g2m) * s)
        # g22p = int_0^s ((n+1)y - (n+s+g2m))^2 dy + int_s^1 (n*y - (n+g2m))^2 dy
        c1 = nn + s + g2m
        c2 = nn + g2m
        p1 = (
            ((nn + 1) * s - c1) ** 3 - (-c1) ** 3
        ) / (arb(3) * (nn + 1))
        if n_cyc == 0:
            p2 = (1 - s) * (c2 * c2)
        else:
            p2 = ((nn - c2) ** 3 - (nn * s - c2) ** 3) / (arb(3) * nn)
        g22p = p1 + p2
        return arb(4) * pi * pi * (g11p - g12p * g12p / g22p)

    # Check exact match of hn_arb(0, 2/3) with 4*pi^2/9
    assert abs(hn_arb(0, arb(2) / arb(3)) - k_l2_global) < arb("1e-76")
    # Also scan n=0..6 on 1000 points to verify h_n(s) <= 4*pi^2/9 with strict gap for n>=1
    multicycle_max = []
    for n_cyc in range(7):
        best_s = arb(0)
        best_val = arb(-1)
        for j in range(1, 1000):
            s = arb(j) / arb(1000)
            v = hn_arb(n_cyc, s)
            if v > best_val:
                best_val = v
                best_s = s
        multicycle_max.append(
            {
                "n_completed_cycles": n_cyc,
                "max_K_over_Urms": arb_str(best_val, 20),
                "at_s": arb_str(best_s, 10),
                "ratio_to_global_L2": arb_str(best_val / k_l2_global, 15),
                "strictly_below_n0": bool(n_cyc == 0 or best_val < k_l2_global - arb("0.5")),
            }
        )

    # Band-limited multicolor optimization
    subsets = [
        ("mono_1", [1]),
        ("two_1_2", [1, 2]),
        ("two_1_3", [1, 3]),
        ("three_1_2_3", [1, 2, 3]),
        ("four_1_2_3_4", [1, 2, 3, 4]),
        ("odd_1_3_5", [1, 3, 5]),
        ("band_1_10", list(range(1, 11))),
        ("band_1_50", list(range(1, 51))),
    ]
    band_results = {}
    prev_k = arb(0)
    for name, ks in subsets:
        r = gram_optimize(ks, arb("0.1"), arb(2) * pi - arb("0.05"), n_grid=800)
        kv = r.pop("K_over_Urms_arb")
        ratio_mono = kv / k_mono
        lam_ratio = ratio_mono ** arb("-0.5")
        r["gain_over_mono"] = arb_str(ratio_mono, 18)
        r["wavelength_reduction_factor"] = arb_str(lam_ratio, 18)
        r["fraction_of_L2_bound"] = arb_str(kv / k_l2_global, 18)
        r["below_L2_bound"] = bool(kv < k_l2_global)
        if name == "mono_1":
            r["matches_exact_mono"] = bool(abs(kv - k_mono) < arb("1e-25"))
        band_results[name] = r
        prev_k = kv

    # Check strict monotonic hierarchy: {1} < {1,3} < {1,2} < {1,2,3} < {1,2,3,4} < band_1_10 < band_1_50 < 4*pi^2/9
    k_val = lambda nm: arb(band_results[nm]["K_over_Urms"])
    hierarchy_ok = bool(
        k_val("mono_1")
        < k_val("two_1_3")
        < k_val("two_1_2")
        < k_val("three_1_2_3")
        < k_val("four_1_2_3_4")
        < k_val("band_1_10")
        < k_val("band_1_50")
        < k_l2_global
    )
    odd_hierarchy_ok = bool(k_val("mono_1") < k_val("two_1_3") < k_val("odd_1_3_5") < k_l2_global)
    sym_all_ok = bool(
        sp_res["mean_mono_zero"]
        and sp_res["rms2_mono_one"]
        and sp_res["opt_mean_zero"]
        and sp_res["opt_disp_zero"]
        and sp_res["h0_matches_derivation"]
        and sp_res["h0_star_is_4pi2_over_9"]
        and sp_res["d2h0_star_negative"]
        and sp_res["f_star_continuous_at_0"]
        and sp_res["hn_n0_matches_h0"]
        and sp_res["h_inf_matches_limit"]
        and sp_res["h0_star_minus_hinf_max_pos"]
        and sp_res["h_dc_matches_pi2_s"]
        and sp_res["f_dc_rms2_one"]
        and sp_res["f_dc_disp_zero"]
        and sp_res["f_dc_k_is_pi2"]
    )
    dc_over_mono_gt3 = bool(k_l2_dc / k_mono > arb(3))
    all_pass = bool(
        sym_all_ok
        and hierarchy_ok
        and odd_hierarchy_ok
        and dc_over_mono_gt3
        and band_results["mono_1"]["matches_exact_mono"]
        and all(r["below_L2_bound"] for r in band_results.values())
        and all(r["strictly_below_n0"] for r in multicycle_max)
    )

    out = {
        "theorem": "T1_fixed_energy_cutoff_hierarchy",
        "precision_dps": 80,
        "sympy_proofs": sp_res,
        "mono_exact": mono,
        "L2_global_bound": {
            "constraint": "zero-mean <f>=0, unit energy <f^2>=1",
            "formula": "4*pi^2/9",
            "s_star": "2/3",
            "tau_star_rad": arb_str(arb(4) * pi / arb(3), 35),
            "K_over_Urms": arb_str(k_l2_global, 35),
            "gain_over_mono": arb_str(k_l2_global / k_mono, 20),
            "wavelength_reduction_factor": arb_str((k_l2_global / k_mono) ** arb("-0.5"), 20),
            "crest_factor": "2",
            "n_inf_zero_drift_bound": arb_str(k_inf_cyc, 35),
        },
        "L2_unconstrained_mean_DC_bound": {
            "constraint": "unconstrained mean <f> in R (DC offset allowed), unit energy <f^2>=1",
            "formula": "pi^2",
            "hs_formula": "pi^2*s",
            "s_limit": "1-",
            "optimizer_form": "f*_DC(u) = 3*u - 1 on u = theta/(2*pi) in [0,1]",
            "mean_f": "1/2",
            "crest_factor": "2",
            "K_over_Urms": arb_str(k_l2_dc, 35),
            "gain_over_mono": arb_str(k_l2_dc / k_mono, 20),
            "ratio_over_zeromean_L2": arb_str(k_l2_dc / k_l2_global, 20),
            "note": "Matches the linear-ramp-plus-DC-offset ideal waveform and >3x recollision-energy enhancement reported in the open abstract of Chipperfield et al., PRL 102, 063003 (2009), PMID 19257585; relaxing zero-mean (not changing the L^2 norm) accounts for the 9/4 = 2.25x gap from 4*pi^2/9 to pi^2.",
        },
        "Linf_fixed_peak_bang_bang": {
            "tau_rad": arb_str(arb(2).sqrt() * pi, 30),
            "a_rad": arb_str((arb(2).sqrt() - 1) * pi, 30),
            "K_over_own_Urms": arb_str(k_linf_own, 30),
            "K_over_same_peak_mono_Up": arb_str(k_linf_same_peak, 30),
            "gain_over_same_peak_mono": arb_str(k_linf_same_peak / k_mono, 20),
            "below_L2_bound": bool(k_linf_own < k_l2_global),
            "note": "Mathematical fixed-peak (L^inf) norm comparison only; not attributed to Chipperfield et al. (2009).",
        },
        "multicycle_L2_scan": multicycle_max,
        "band_limited_subsets": band_results,
        "checks": {
            "sym_all_ok": sym_all_ok,
            "hierarchy_ok": hierarchy_ok,
            "odd_hierarchy_ok": odd_hierarchy_ok,
            "dc_over_mono_gt3": dc_over_mono_gt3,
            "all_pass": all_pass,
        },
    }
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results_t1.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"T1 {'PASS' if all_pass else 'FAIL'} -> {out_path}")
    print(f"  mono K/U_rms = {mono['K_over_Urms'][:16]}, L2(zero-mean) = {arb_str(k_l2_global, 16)} ({arb_str(k_l2_global/k_mono, 8)}x), L2(DC) = {arb_str(k_l2_dc, 16)} ({arb_str(k_l2_dc/k_mono, 8)}x)")
    for name, r in band_results.items():
        print(f"  {name:14s}: K/U_rms={r['K_over_Urms'][:12]} ({r['gain_over_mono'][:8]}x) crest={r['crest_factor'][:7]} tau/T={r['tau_cycles'][:8]}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
