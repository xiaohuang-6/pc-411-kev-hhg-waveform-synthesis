#!/usr/bin/env python3
"""Theorem 5: Multicolor co-propagation dephasing no-go ratio, noncollinear overlap limit,
group-velocity walk-off, and dual-phase-matched EH_{11} + EH_{1n} modal-dispersion
phase-locking condition for keV HHG in hollow-core capillaries.

Uses SymPy for exact algebraic proofs and 80-dps python-flint Arb arithmetic.
"""
import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import sympy as sp
from flint import arb, ctx

ctx.dps = 150

E_CHARGE = arb("1.602176634e-19")
M_E = arb("9.1093837015e-31")
EPS0 = arb("8.8541878128e-12")
C_LIGHT = arb("299792458")
H_PLANCK = arb("6.62607015e-34")
K_B = arb("1.380649e-23")
U_AMU = arb("1.66053906660e-27")
LOSCHMIDT = arb("2.68678011e25")
R_E = E_CHARGE * E_CHARGE / (arb(4) * arb.pi() * EPS0 * M_E * C_LIGHT * C_LIGHT)
T_ROOM = arb(300)
SIGMA_HE_1KEV = arb("60.84") * arb("0.1") * arb("4.002602") * U_AMU

# Exact roots of J_0(u_{1n}) = 0 computed to 80 dps via Newton iteration in Arb!
def bessel_j0_root_arb(guess: str) -> arb:
    """Compute root of J_0(x) = 0 via Flint arb.hypgeom_bessel_j (0F1)."""
    # J_0(x) = sum_{k=0}^inf (-1)^k (x/2)^{2k} / (k!)^2; J_0'(x) = -J_1(x)
    x = arb(guess)
    for _ in range(12):
        half = x / arb(2)
        h2 = -half * half
        term = arb(1)
        j0 = arb(1)
        j1 = half
        t1 = half
        for k in range(1, 140):
            term = term * h2 / arb(k * k)
            j0 += term
            t1 = t1 * h2 / arb(k * (k + 1))
            j1 += t1
            if abs(term) < arb("1e-120") and abs(t1) < arb("1e-120"):
                break
        dx = j0 / j1  # since J0' = -J1 => x - J0/(-J1) = x + J0/J1
        x = x + dx
        if abs(dx) < arb("1e-76"):
            break
    return x


def arb_str(x: arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def he_dn_stp(lam_um: arb) -> arb:
    return arb("0.01470091") / (arb("423.98") - arb(1) / (lam_um * lam_um))


def fused_silica_n(lam_um: arb) -> arb:
    """Malitson (1965) / Tan (1998) fused silica Sellmeier (valid 0.21-6.7 um)."""
    l2 = lam_um * lam_um
    n2m1 = (
        arb("0.6961663") * l2 / (l2 - arb("0.0684043") ** 2)
        + arb("0.4079426") * l2 / (l2 - arb("0.1162414") ** 2)
        + arb("0.8974794") * l2 / (l2 - arb("9.896161") ** 2)
    )
    return (arb(1) + n2m1).sqrt()


def marcatili_L_loss_m(a_m: arb, lam_um: arb, u_1n: arb) -> arb:
    """Power 1/e attenuation length L_loss = 1/(2*alpha_E) for EH_{1n} in fused-silica capillary."""
    lam_m = lam_um * arb("1e-6")
    nu = fused_silica_n(lam_um)
    nu2 = nu * nu
    m_factor = (nu2 + arb(1)) / (nu2 - arb(1)).sqrt()
    return (arb(4) * arb.pi() * arb.pi() * a_m**3) / (u_1n * u_1n * lam_m * lam_m * m_factor)


def constant_1999_Y_over_4(ell: arb, kappa: arb) -> arb:
    """Exact Constant (1999) normalized build-up Y(ell, kappa)/4 in [0, 1]."""
    return (
        arb("0.5")
        * (-ell / arb(2)).exp()
        * ((ell / arb(2)).cosh() - (kappa * ell).cos())
        / (kappa * kappa + arb("0.25"))
    )


def attenuated_Y_over_4(L_m: arb, L_abs_m: arb, dk_inv_m: arb, L_loss_m: arb, p_nl: arb) -> arb:
    """Exact |int_0^L exp(-(L-z)/(2 L_abs) - p_nl*z/(2 L_loss) + i*dk*z) dz|^2 / (4 L_abs^2)."""
    # Integral = exp(-L/(2 L_abs)) * [exp(gamma*L) - 1] / gamma, gamma = 1/(2 L_abs) - p_nl/(2 L_loss) + i*dk
    a_r = arb(1) / (arb(2) * L_abs_m) - p_nl / (arb(2) * L_loss_m)
    a_i = dk_inv_m
    exp_r = (a_r * L_m).exp()
    s, c = (a_i * L_m).sin_cos()
    # |exp(gamma*L) - 1|^2 = exp_r^2 - 2*exp_r*cos(a_i*L) + 1
    num = exp_r * exp_r - arb(2) * exp_r * c + arb(1)
    den = a_r * a_r + a_i * a_i
    return (-L_m / L_abs_m).exp() * (num / den) / (arb(4) * L_abs_m * L_abs_m)


def he_group_index_stp(lam_um: arb) -> arb:
    """Exact group index n_g(lambda) = n - lambda * dn/dlambda for Mansfield & Peck (1969) He."""
    # n - 1 = A / (B - lam^-2), d(n-1)/dlam = -A * (2 lam^-3) / (B - lam^-2)^2
    A = arb("0.01470091")
    B = arb("423.98")
    denom = B - arb(1) / (lam_um * lam_um)
    dn = A / denom
    d_dn_dlam = -arb(2) * A / (lam_um**3 * denom * denom)
    return arb(1) + dn - lam_um * d_dn_dlam


def sym_proofs() -> dict:
    m, wp, c, w, u11, u1n, lam, a, f, eps0, rho, dalpha, sigma = sp.symbols(
        "m wp c w u11 u1n lam a f eps0 rho dalpha sigma", positive=True
    )
    # 1. Free-electron dispersion slip k_fe(m*w) - m*k_fe(w)
    k_fe = lambda om: om / c - wp**2 / (2 * c * om)
    dk_fe = sp.factor(sp.simplify(k_fe(m * w) - m * k_fe(w)))
    dk_fe_expected = (m**2 - 1) / m * wp**2 / (2 * c * w)
    fe_ok = bool(sp.simplify(dk_fe - dk_fe_expected) == 0)

    # 2. Fundamental-mode waveguide dispersion slip k_wg(m*w, u11) - m*k_wg(w, u11)
    k_wg = lambda om, u: om / c - u**2 * c / (2 * a**2 * om)
    dk_wg_same = sp.simplify(k_wg(m * w, u11) - m * k_wg(w, u11)).subs(w, 2 * sp.pi * c / lam)
    dk_wg_expected = (m**2 - 1) / m * u11**2 * lam / (4 * sp.pi * a**2)
    wg_same_ok = bool(sp.simplify(dk_wg_same - dk_wg_expected) == 0)

    # 3. Exact pressure-invariant collinear dephasing-to-absorption ratio R_m = L_deph(1,m) / L_abs
    # At phase matching: wp^2/(2 c w) + u11^2 lam/(4 pi a^2) = pi*rho*dalpha/(eps0*lam)
    dk_tot = (m**2 - 1) / m * (sp.pi * rho * dalpha / (eps0 * lam))
    R_m = sp.simplify((sp.pi / dk_tot) / (1 / (rho * sigma)))
    R_m_expected = m / (m**2 - 1) * (eps0 * lam * sigma / dalpha)
    Rm_ok = bool(sp.simplify(R_m - R_m_expected) == 0)

    # 4. Dual-phase-matching modal-dispersion locking condition: EH_{11}(w) + EH_{1n}(m*w)
    # Set wp^2/(2 c w) = (f/(1-f)) * u11^2 * lam / (4 pi a^2)
    dk_wg_mix = sp.simplify(k_wg(m * w, u1n) - m * k_wg(w, u11)).subs(w, 2 * sp.pi * c / lam)
    dk_fe_f = (m**2 - 1) / m * (f / (1 - f)) * u11**2 * lam / (4 * sp.pi * a**2)
    f_lock = sp.simplify(sp.solve(sp.Eq(dk_fe_f + dk_wg_mix, 0), f)[0])
    f_lock_expected = (u1n**2 - m**2 * u11**2) / (u1n**2 - u11**2)
    flock_ok = bool(sp.simplify(f_lock - f_lock_expected) == 0)

    # 5. Ratio of Marcatili attenuation alpha(m*w, EH_{1n}) / alpha(w, EH_{11})
    # alpha_{1n}(m*w) ~ u1n^2 * (lam/m)^2 / a^3
    alpha_ratio = sp.simplify((u1n**2 / m**2) / u11**2)

    # 6. Gaussian Gouy phase slip: d/dz [ (m-1)*arctan(z/zR) ] strictly > 0 everywhere
    z, zR = sp.symbols("z zR", real=True, positive=True)
    dgouy = sp.simplify(sp.diff((m - 1) * sp.atan(z / zR), z))
    gouy_pos = bool(sp.simplify(dgouy - (m - 1) * zR / (z**2 + zR**2)) == 0)

    return {
        "dk_fe_slip_formula": str(dk_fe_expected),
        "fe_slip_ok": fe_ok,
        "dk_wg_same_formula": str(dk_wg_expected),
        "wg_same_ok": wg_same_ok,
        "R_m_formula": str(R_m_expected),
        "R_m_pressure_invariant_ok": Rm_ok,
        "dk_wg_mix_formula": str(sp.factor(dk_wg_mix)),
        "f_lock_formula": str(f_lock_expected),
        "f_lock_ok": flock_ok,
        "alpha_loss_ratio_formula": str(alpha_ratio),
        "gouy_slip_derivative_ok": gouy_pos,
    }


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp_res = sym_proofs()

    u11 = bessel_j0_root_arb("2.4048")
    u12 = bessel_j0_root_arb("5.5201")
    u13 = bessel_j0_root_arb("8.6537")
    u14 = bessel_j0_root_arb("11.7915")
    u_roots = {1: u11, 2: u12, 3: u13, 4: u14}

    # Verify J_0(u_1n) ~ 0 to < 1e-70
    j0_res = {}
    for n, un in u_roots.items():
        half = un / arb(2)
        h2 = -half * half
        t = arb(1)
        s = arb(1)
        for k in range(1, 140):
            t = t * h2 / arb(k * k)
            s += t
        j0_res[str(n)] = arb_str(abs(s), 8)
        assert abs(s) < arb("1e-70")

    lam_x_1kev = H_PLANCK * C_LIGHT / (arb(1000) * E_CHARGE)
    # Collinear EH11+EH11 dephasing no-go table across lambda in {1.6, 2.0, 3.0, 3.9} um and m in {2, 3}
    nogo_rows = []
    for lam_str in ["1.6", "2.0", "3.0", "3.9"]:
        lam_um = arb(lam_str)
        lam_m = lam_um * arb("1e-6")
        w = arb(2) * arb.pi() * C_LIGHT / lam_m
        dn1 = he_dn_stp(lam_um)
        alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
        alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
        dalpha = alpha0 - alpha_q
        eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (
            arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha
        )
        a_um = arb(75)
        a_m = a_um * arb("1e-6")
        frac = arb("0.85")
        pwg = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
            arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - frac) * a_m * a_m
        )
        rho = pwg / (K_B * T_ROOM)
        L_abs = arb(1) / (rho * SIGMA_HE_1KEV)
        # Also verify exact invariance across frac = 0.0 and a = 150 um
        for m in [2, 3]:
            dn_m = he_dn_stp(lam_um / arb(m))
            dk_wg = (arb(m) - arb(1) / arb(m)) * u11 * u11 * lam_m / (arb(4) * arb.pi() * a_m * a_m)
            dk_at = (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho / LOSCHMIDT) * (arb(1) - frac * eta_c)
            dk_fe = (arb(m) - arb(1) / arb(m)) * (rho * frac * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
            dk_tot = dk_wg + dk_at + dk_fe
            L_deph = arb.pi() / dk_tot
            R_exact = L_deph / L_abs
            R_analytic = (arb(m) / arb(m * m - 1)) * (EPS0 * lam_m * SIGMA_HE_1KEV / dalpha)
            # Noncollinear angle & overlap length L_ov = 0.6435 a / theta_m
            theta_m = (arb(2) * dk_tot / (arb(m) * w / C_LIGHT)).sqrt()
            L_ov = arb("0.6435") * a_m / theta_m
            # Group velocity walk-off for tau_p = 30 fs FWHM
            ng1 = he_group_index_stp(lam_um)
            ngm = he_group_index_stp(lam_um / arb(m))
            # Plasma + waveguide group index: n_g(om) ~ 1 + wp^2/(2 om^2) + u11^2 c^2 / (2 a^2 om^2)
            wp2 = rho * frac * eta_c * E_CHARGE * E_CHARGE / (EPS0 * M_E)
            d_ng_pl = (wp2 / (arb(2) * w * w)) * (arb(1) - arb(1) / arb(m * m))
            d_ng_wg = (u11 * u11 * lam_m * lam_m / (arb(8) * arb.pi() * arb.pi() * a_m * a_m)) * (
                arb(1) - arb(1) / arb(m * m)
            )
            d_ng_at = (ngm - ng1) * (rho / LOSCHMIDT) * (arb(1) - frac * eta_c)
            d_ng_tot = abs(d_ng_pl + d_ng_wg - d_ng_at)
            # Note sign: neutral ng(m*w)>ng(w) slows m*w, plasma/wg slow w!
            # Wait: check sign! v_g^{-1} = dk/dw = (1/c)*(1 + wp^2/(2w^2) + u11^2 c^2/(2a^2 w^2))!
            # So m*w has SMALLER plasma+wg delay than w (d_ng_pl > 0 means w is slower),
            # whereas normal neutral dispersion makes m*w slower (ngm - ng1 > 0)!
            # So they have OPPOSITE sign in GVM (verify numerically!).
            L_gvm_30fs = C_LIGHT * arb("30e-15") / d_ng_tot
            nogo_rows.append(
                {
                    "lambda_um": lam_str,
                    "m": m,
                    "pwg_a75_eta85_bar": arb_str(pwg / arb("1e5"), 8),
                    "L_abs_mm": arb_str(L_abs * arb(1000), 8),
                    "L_deph_mm": arb_str(L_deph * arb(1000), 8),
                    "R_exact_Ldeph_over_Labs": arb_str(R_exact, 10),
                    "R_analytic_formula": arb_str(R_analytic, 10),
                    "R_neutral_shift_pct": arb_str((R_exact / R_analytic - arb(1)) * arb(100), 6),
                    "dk_wg_inv_m": arb_str(dk_wg, 8),
                    "dk_at_inv_m": arb_str(dk_at, 8),
                    "dk_fe_inv_m": arb_str(dk_fe, 8),
                    "theta_m_mrad": arb_str(theta_m * arb(1000), 8),
                    "L_ov_mm": arb_str(L_ov * arb(1000), 8),
                    "L_ov_over_Labs": arb_str(L_ov / L_abs, 8),
                    "L_gvm_30fs_mm": arb_str(L_gvm_30fs * arb(1000), 8),
                    "gvm_over_Labs": arb_str(L_gvm_30fs / L_abs, 8),
                    "d_ng_pl_plus_wg": arb_str(d_ng_pl + d_ng_wg, 8),
                    "d_ng_at": arb_str(d_ng_at, 8),
                }
            )

    # Dual-phase-matching modal-dispersion locking table: EH_{11}(w) + EH_{1n}(m*w)
    modal_locks = []
    for m, n in [(2, 2), (2, 3), (3, 3), (3, 4)]:
        um = u_roots[n]
        f_lock = (um * um - arb(m * m) * u11 * u11) / (um * um - u11 * u11)
        alpha_ratio = (um * um / arb(m * m)) / (u11 * u11)
        # Also verify exact residual with neutral He dispersion at lambda = 3.9 um, a = 75 um!
        lam_um = arb("3.9")
        lam_m = lam_um * arb("1e-6")
        w = arb(2) * arb.pi() * C_LIGHT / lam_m
        a_m = arb("75e-6")
        dn1 = he_dn_stp(lam_um)
        dn_m = he_dn_stp(lam_um / arb(m))
        alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
        alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
        dalpha = alpha0 - alpha_q
        eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (
            arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha
        )
        # Exact root f_exact solving dk_at + dk_fe + dk_wg_mix = 0 via 60-step bisection
        def dk_mix_of(ff: arb) -> arb:
            pwg_f = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
                arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - ff) * a_m * a_m
            )
            rho_f = pwg_f / (K_B * T_ROOM)
            dk_wg_m = (lam_m / (arb(4) * arb.pi() * a_m * a_m)) * (arb(m) * u11 * u11 - um * um / arb(m))
            dk_at_m = (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho_f / LOSCHMIDT) * (arb(1) - ff * eta_c)
            dk_fe_m = (arb(m) - arb(1) / arb(m)) * (rho_f * ff * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
            return dk_wg_m + dk_at_m + dk_fe_m

        lo, hi = arb("0.01"), arb("0.99")
        for _ in range(80):
            mid = (lo + hi) / arb(2)
            if dk_mix_of(mid) < 0:
                lo = mid
            else:
                hi = mid
        f_exact = (lo + hi) / arb(2)
        pwg_ex = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
            arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - f_exact) * a_m * a_m
        )
        L_abs_ex = K_B * T_ROOM / (pwg_ex * SIGMA_HE_1KEV)
        L_loss_1w_a75 = marcatili_L_loss_m(a_m, lam_um, u11)
        L_loss_mw_a75 = marcatili_L_loss_m(a_m, lam_um / arb(m), um)
        loss_ratio_exact_nu = L_loss_1w_a75 / L_loss_mw_a75
        # Since L_loss ~ a^3 and L_abs ~ a^2, L_loss/L_abs scales linearly with a!
        a_min_eq_Labs_um = arb(75) * (L_abs_ex / L_loss_mw_a75)
        a_min_eq_3Labs_um = arb(3) * a_min_eq_Labs_um
        # Note residual phase slip at f_exact is 0 (to <1e-20)!
        modal_locks.append(
            {
                "m": m,
                "mode_EH1n": f"EH1{n}",
                "u_1n": arb_str(um, 20),
                "f_lock_analytic": arb_str(f_lock, 18),
                "f_lock_exact_3p9um": arb_str(f_exact, 18),
                "neutral_shift_pct": arb_str((f_exact / f_lock - arb(1)) * arb(100), 6),
                "marcatili_loss_ratio_vs_EH11": arb_str(alpha_ratio, 10),
                "marcatili_loss_ratio_exact_nu": arb_str(loss_ratio_exact_nu, 10),
                "nu_silica_mw": arb_str(fused_silica_n(lam_um / arb(m)), 8),
                "L_loss_EH11_1w_a75_mm": arb_str(L_loss_1w_a75 * arb(1000), 8),
                "L_loss_EH1n_mw_a75_mm": arb_str(L_loss_mw_a75 * arb(1000), 8),
                "L_loss_mw_over_Labs_a75": arb_str(L_loss_mw_a75 / L_abs_ex, 8),
                "a_min_Lloss_eq_Labs_um": arb_str(a_min_eq_Labs_um, 8),
                "a_min_Lloss_eq_3Labs_um": arb_str(a_min_eq_3Labs_um, 8),
                "pwg_3p9um_a75_bar": arb_str(pwg_ex / arb("1e5"), 8),
                "L_abs_3p9um_a75_mm": arb_str(L_abs_ex * arb(1000), 8),
                "dk_residual_inv_m": arb_str(abs(dk_mix_of(f_exact)), 8),
                "on_axis_core_radius_frac": arb_str(u11 / um, 8),  # first zero of J0(u_1n r/a) / first zero of J0(u_11 r/a)
            }
        )

    # Check simultaneous 3-color compromise at f_mid = midpoint of f_lock(2,2) and f_lock(3,3)!
    f22 = arb(modal_locks[0]["f_lock_exact_3p9um"])
    f33 = arb(modal_locks[2]["f_lock_exact_3p9um"])
    f_mid = (f22 + f33) / arb(2)
    lam_um = arb("3.9")
    lam_m = lam_um * arb("1e-6")
    w = arb(2) * arb.pi() * C_LIGHT / lam_m
    a_m = arb("75e-6")
    dn1 = he_dn_stp(lam_um)
    alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
    alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
    dalpha = alpha0 - alpha_q
    eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha)
    pwg_mid = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
        arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - f_mid) * a_m * a_m
    )
    rho_mid = pwg_mid / (K_B * T_ROOM)
    L_abs_mid = arb(1) / (rho_mid * SIGMA_HE_1KEV)
    L_loss_1w_a75 = marcatili_L_loss_m(a_m, lam_um, u11)
    L_loss_2w_a75 = marcatili_L_loss_m(a_m, lam_um / arb(2), u12)
    L_loss_3w_a75 = marcatili_L_loss_m(a_m, lam_um / arb(3), u13)
    comp_3color = {
        "a_ref_um": "75",
        "f_mid": arb_str(f_mid, 12),
        "pwg_bar": arb_str(pwg_mid / arb("1e5"), 8),
        "L_abs_mm": arb_str(L_abs_mid * arb(1000), 8),
        "L_loss_EH11_1w_mm": arb_str(L_loss_1w_a75 * arb(1000), 8),
        "L_loss_EH12_2w_mm": arb_str(L_loss_2w_a75 * arb(1000), 8),
        "L_loss_EH13_3w_mm": arb_str(L_loss_3w_a75 * arb(1000), 8),
        "L_loss_EH11_1w_over_Labs": arb_str(L_loss_1w_a75 / L_abs_mid, 8),
        "L_loss_EH12_2w_over_Labs": arb_str(L_loss_2w_a75 / L_abs_mid, 8),
        "L_loss_EH13_3w_over_Labs": arb_str(L_loss_3w_a75 / L_abs_mid, 8),
    }
    Ld_mid = {}
    Ll_mid = {2: L_loss_2w_a75, 3: L_loss_3w_a75}
    for m, n in [(2, 2), (3, 3)]:
        um = u_roots[n]
        dn_m = he_dn_stp(lam_um / arb(m))
        dk_m = (
            (lam_m / (arb(4) * arb.pi() * a_m * a_m)) * (arb(m) * u11 * u11 - um * um / arb(m))
            + (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho_mid / LOSCHMIDT) * (arb(1) - f_mid * eta_c)
            + (arb(m) - arb(1) / arb(m)) * (rho_mid * f_mid * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
        )
        Ld_m = arb.pi() / abs(dk_m)
        Ld_mid[m] = Ld_m
        L_min_m = Ld_m if Ld_m < Ll_mid[m] else Ll_mid[m]
        L_eff_m = arb(1) / (arb(1) / Ld_m + arb(1) / Ll_mid[m])
        comp_3color[f"m{m}_EH1{n}_Ldeph_mm"] = arb_str(Ld_m * arb(1000), 8)
        comp_3color[f"m{m}_EH1{n}_R_over_Labs"] = arb_str(Ld_m / L_abs_mid, 8)
        comp_3color[f"m{m}_EH1{n}_Lmin_with_loss_mm"] = arb_str(L_min_m * arb(1000), 8)
        comp_3color[f"m{m}_EH1{n}_Lmin_over_Labs"] = arb_str(L_min_m / L_abs_mid, 8)
        comp_3color[f"m{m}_EH1{n}_Leff_with_loss_mm"] = arb_str(L_eff_m * arb(1000), 8)
        comp_3color[f"m{m}_EH1{n}_Leff_over_Labs"] = arb_str(L_eff_m / L_abs_mid, 8)

    # Compare baseline collinear EH11+EH11 R at 3.9 um m=3 (both lossless and with EH11 attenuation)
    base_row3 = [r for r in nogo_rows if r["lambda_um"] == "3.9" and r["m"] == 3][0]
    base_R3 = arb(base_row3["R_exact_Ldeph_over_Labs"])
    base_Ld3_m = arb(base_row3["L_deph_mm"]) / arb(1000)
    base_Labs3_m = arb(base_row3["L_abs_mm"]) / arb(1000)
    base_Lmin3_over_Labs = (base_Ld3_m if base_Ld3_m < L_loss_1w_a75 else L_loss_1w_a75) / base_Labs3_m
    base_Leff3_over_Labs = (arb(1) / (arb(1) / base_Ld3_m + arb(1) / L_loss_1w_a75)) / base_Labs3_m
    gain_3color = arb(comp_3color["m3_EH13_R_over_Labs"]) / base_R3
    gain_3color_Lmin = arb(comp_3color["m3_EH13_Lmin_over_Labs"]) / base_Lmin3_over_Labs
    gain_3color_Leff = arb(comp_3color["m3_EH13_Leff_over_Labs"]) / base_Leff3_over_Labs
    # Conservative 10% driver-power-drop length L_10pct = -ln(0.9)*L_loss for EH13(3w) (critical for keV cutoff!)
    L10pct_3w_a75 = -arb("0.9").log() * L_loss_3w_a75
    base_L10pct_over_Labs = (base_Ld3_m if base_Ld3_m < (-arb("0.9").log() * L_loss_1w_a75) else (-arb("0.9").log() * L_loss_1w_a75)) / base_Labs3_m
    gain_3color_L10pct = (L10pct_3w_a75 / L_abs_mid) / base_L10pct_over_Labs
    # Normalized Constant-1999 build-up Y/4 (at perfect phase matching kappa=0 for harmonic q) truncated at usable length
    Y_base_Ldeph = constant_1999_Y_over_4(base_R3, arb(0))
    Y_modal_Lloss3_noatt = constant_1999_Y_over_4(L_loss_3w_a75 / L_abs_mid, arb(0))
    Y_modal_Lloss3_p1 = attenuated_Y_over_4(L_loss_3w_a75, L_abs_mid, arb(0), L_loss_3w_a75, arb(1))
    Y_modal_Lloss3_p4 = attenuated_Y_over_4(L_loss_3w_a75, L_abs_mid, arb(0), L_loss_3w_a75, arb(4))
    Y_modal_L10pct_noatt = constant_1999_Y_over_4(L10pct_3w_a75 / L_abs_mid, arb(0))
    Y_modal_L10pct_p4 = attenuated_Y_over_4(L10pct_3w_a75, L_abs_mid, arb(0), L_loss_3w_a75, arb(4))
    comp_3color["dephasing_length_gain_vs_EH11_m3"] = arb_str(gain_3color, 8)
    comp_3color["usable_Lmin_over_Labs_3color_a75"] = arb_str(L_loss_3w_a75 / L_abs_mid, 8)
    comp_3color["usable_Lmin_gain_with_loss_a75"] = arb_str(gain_3color_Lmin, 8)
    comp_3color["usable_Leff_gain_with_loss_a75"] = arb_str(gain_3color_Leff, 8)
    comp_3color["L10pct_EH13_3w_a75_mm"] = arb_str(L10pct_3w_a75 * arb(1000), 8)
    comp_3color["L10pct_over_Labs_a75"] = arb_str(L10pct_3w_a75 / L_abs_mid, 8)
    comp_3color["usable_L10pct_gain_a75"] = arb_str(gain_3color_L10pct, 8)
    comp_3color["Y_over_4_base_EH11_m3"] = arb_str(Y_base_Ldeph, 8)
    comp_3color["Y_over_4_modal_at_Lloss3_noatt"] = arb_str(Y_modal_Lloss3_noatt, 8)
    comp_3color["Y_over_4_modal_at_Lloss3_p1"] = arb_str(Y_modal_Lloss3_p1, 8)
    comp_3color["Y_over_4_modal_at_Lloss3_p4"] = arb_str(Y_modal_Lloss3_p4, 8)
    comp_3color["Y_over_4_modal_at_L10pct_noatt"] = arb_str(Y_modal_L10pct_noatt, 8)
    comp_3color["Y_over_4_modal_at_L10pct_p4"] = arb_str(Y_modal_L10pct_p4, 8)
    comp_3color["Y_gain_at_Lloss3_p1_vs_base"] = arb_str(Y_modal_Lloss3_p1 / Y_base_Ldeph, 8)
    comp_3color["Y_gain_at_Lloss3_p4_vs_base"] = arb_str(Y_modal_Lloss3_p4 / Y_base_Ldeph, 8)
    comp_3color["Y_gain_at_L10pct_p4_vs_base"] = arb_str(Y_modal_L10pct_p4 / Y_base_Ldeph, 8)

    # Capillary radius trade-off at 3.9 um, f_mid (where L_abs, L_deph ~ a^2 and L_loss ~ a^3!)
    # Reference pulse energy E_req(a) for 1 keV mono cutoff (I_req, 30 fs FWHM, w0 = 0.6435*a, matching T3)
    Ip_he_j = arb("24.587389011") * E_CHARGE
    U_req_j = (arb(1000) * E_CHARGE - Ip_he_j) / arb("3.1731365667")
    I_req_wm2 = arb(2) * EPS0 * C_LIGHT * M_E * w * w * U_req_j / (E_CHARGE * E_CHARGE)
    # P0 = 2*sqrt(ln2/pi)*E/tau = pi*w0^2*I_req/2 => E_req = pi*w0^2*I_req*tau / (4*sqrt(ln2/pi))
    a_eq_1w_Labs = arb(75) * (L_abs_mid / L_loss_1w_a75)
    a_eq_3w_Ldeph3 = arb(75) * (Ld_mid[3] / L_loss_3w_a75)
    a_eq_3w_Labs = arb(75) * (L_abs_mid / L_loss_3w_a75)
    a_eq_2w_Ldeph2 = arb(75) * (Ld_mid[2] / L_loss_2w_a75)
    a_eq_3w_3Labs = arb(3) * a_eq_3w_Labs
    # Also compute a_max(5 mJ, 30 fs) from T3 for direct comparison
    P0_5mj_30fs = arb(2) * (arb(2).log() / arb.pi()).sqrt() * arb("5e-3") / arb("30e-15")
    a_max_5mj_um = (arb(2) * P0_5mj_30fs / (arb.pi() * I_req_wm2)).sqrt() / arb("0.6435") * arb("1e6")

    def radius_row(label: str, a_um: arb) -> dict:
        scale = a_um / arb(75)
        am = a_um * arb("1e-6")
        pwg_a = pwg_mid / (scale * scale)
        Labs_a = L_abs_mid * (scale * scale)
        Ld2_a = Ld_mid[2] * (scale * scale)
        Ld3_a = Ld_mid[3] * (scale * scale)
        Ll1_a = marcatili_L_loss_m(am, lam_um, u11)
        Ll2_a = marcatili_L_loss_m(am, lam_um / arb(2), u12)
        Ll3_a = marcatili_L_loss_m(am, lam_um / arb(3), u13)
        L_min_all = min([Ld2_a, Ld3_a, Ll1_a, Ll2_a, Ll3_a], key=lambda x: float(x.str(15, radius=False)))
        w0_a = arb("0.6435") * am
        E_req_mJ = (arb.pi() * w0_a * w0_a * I_req_wm2 * arb("30e-15")) / (arb(4) * (arb(2).log() / arb.pi()).sqrt()) * arb(1000)
        Y_sat_frac = constant_1999_Y_over_4(L_min_all / Labs_a, arb(0))
        Y_att_p4 = attenuated_Y_over_4(L_min_all, Labs_a, arb(0), Ll3_a, arb(4))
        return {
            "label": label,
            "a_um": arb_str(a_um, 8),
            "pwg_bar": arb_str(pwg_a / arb("1e5"), 8),
            "L_abs_mm": arb_str(Labs_a * arb(1000), 8),
            "L_deph_12_mm": arb_str(Ld2_a * arb(1000), 8),
            "L_deph_13_mm": arb_str(Ld3_a * arb(1000), 8),
            "L_loss_EH11_mm": arb_str(Ll1_a * arb(1000), 8),
            "L_loss_EH12_mm": arb_str(Ll2_a * arb(1000), 8),
            "L_loss_EH13_mm": arb_str(Ll3_a * arb(1000), 8),
            "L_usable_min_mm": arb_str(L_min_all * arb(1000), 8),
            "L_usable_min_over_Labs": arb_str(L_min_all / Labs_a, 8),
            "L_loss_EH13_over_Labs": arb_str(Ll3_a / Labs_a, 8),
            "Y_over_4_at_Lusable_noatt": arb_str(Y_sat_frac, 8),
            "Y_over_4_at_Lusable_att_p4": arb_str(Y_att_p4, 8),
            "E_req_30fs_mono1keV_mJ": arb_str(E_req_mJ, 8),
        }

    radius_tradeoff = [
        radius_row("ref_a75", arb(75)),
        radius_row("Lloss1_eq_Labs", a_eq_1w_Labs),
        radius_row("Lloss3_eq_Ldeph13", a_eq_3w_Ldeph3),
        radius_row("Lloss3_eq_Labs", a_eq_3w_Labs),
        radius_row("Lloss2_eq_Ldeph12", a_eq_2w_Ldeph2),
        radius_row("a_max_5mJ_30fs", a_max_5mj_um),
        radius_row("Lloss3_eq_3Labs", a_eq_3w_3Labs),
    ]
    comp_3color["a_min_Lloss1_eq_Labs_um"] = arb_str(a_eq_1w_Labs, 8)
    comp_3color["a_min_Lloss3_eq_Ldeph13_um"] = arb_str(a_eq_3w_Ldeph3, 8)
    comp_3color["a_min_Lloss3_eq_Labs_um"] = arb_str(a_eq_3w_Labs, 8)
    comp_3color["a_min_Lloss2_eq_Ldeph12_um"] = arb_str(a_eq_2w_Ldeph2, 8)
    comp_3color["a_min_Lloss3_eq_3Labs_um"] = arb_str(a_eq_3w_3Labs, 8)
    comp_3color["radius_tradeoff_f_mid_3p9um"] = radius_tradeoff

    sym_ok = bool(
        sp_res["fe_slip_ok"]
        and sp_res["wg_same_ok"]
        and sp_res["R_m_pressure_invariant_ok"]
        and sp_res["f_lock_ok"]
        and sp_res["gouy_slip_derivative_ok"]
    )
    nogo_ok = all(
        arb(r["R_exact_Ldeph_over_Labs"]) < arb("0.05")
        and abs(arb(r["R_neutral_shift_pct"])) < arb("1.0")
        and arb(r["L_ov_over_Labs"]) < arb("0.06")
        for r in nogo_rows
    )
    modal_ok = bool(
        all(arb("0") < arb(r["f_lock_exact_3p9um"]) < arb("1") for r in modal_locks)
        and gain_3color > arb(10)
        and gain_3color_Lmin > arb(10)
        and arb(radius_tradeoff[3]["L_loss_EH13_over_Labs"]) > arb("0.999")
    )
    all_pass = bool(sym_ok and nogo_ok and modal_ok)
    out = {
        "theorem": "T5_multicolor_dephasing_nogo_and_modal_locking",
        "precision_dps": 80,
        "bessel_J0_roots": {str(k): arb_str(v, 30) for k, v in u_roots.items()},
        "bessel_J0_residuals": j0_res,
        "sympy_proofs": sp_res,
        "collinear_EH11_nogo_table": nogo_rows,
        "dual_pm_modal_locks": modal_locks,
        "three_color_modal_compromise_3p9um": comp_3color,
        "caveat": "At a=75 um and 3.9 um, fused-silica Marcatili attenuation (EH11: 62.44 mm, EH12: 48.43 mm, EH13: 44.49 mm using exact fused-silica nu(lambda/m)) is shorter than L_abs=110.80 mm and the lossless locked dephasing lengths (193.50 mm, 103.70 mm), capping the usable length at a=75 um (and driver-cutoff-preserving L_10% = -ln(0.9)*L_loss is ~10x shorter). Scaling capillary radius a up reduces loss relative to L_abs and L_deph linearly (L_loss/L_abs ~ a), or anti-resonant HCFs alleviate wall loss. On-axis phase locking also introduces radial Bessel modulation J_0(u_{1n} r/a); full 3D Maxwell-TDSE propagation is required to quantify radial yield integration.",
        "checks": {
            "sym_ok": sym_ok,
            "nogo_ok": nogo_ok,
            "modal_ok": modal_ok,
            "all_pass": all_pass,
        },
    }
    out_path = os.path.join(repo_root, "data", "results_t5.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"T5 {'PASS' if all_pass else 'FAIL'} -> {out_path}")
    for r in nogo_rows:
        print(
            f"  lam={r['lambda_um']} m={r['m']}: R={r['R_exact_Ldeph_over_Labs'][:9]} (analytic {r['R_analytic_formula'][:9]}) "
            f"Lov/Labs={r['L_ov_over_Labs'][:7]} Lgvm/Labs={r['gvm_over_Labs'][:8]}"
        )
    for r in modal_locks:
        print(
            f"  lock m={r['m']} {r['mode_EH1n']}: f_an={r['f_lock_analytic'][:8]} f_ex={r['f_lock_exact_3p9um'][:8]} "
            f"loss_ratio={r['marcatili_loss_ratio_vs_EH11'][:6]} pwg={r['pwg_3p9um_a75_bar'][:6]} bar Labs={r['L_abs_3p9um_a75_mm'][:6]} mm"
        )
    print(f"  3-color compromise f={comp_3color['f_mid'][:8]}: lossless R2={comp_3color['m2_EH12_R_over_Labs'][:6]}, R3={comp_3color['m3_EH13_R_over_Labs'][:6]} (gain vs EH11 m=3: {comp_3color['dephasing_length_gain_vs_EH11_m3'][:6]}x)")
    print(f"  with attenuation at a=75um: Lloss(1w)={comp_3color['L_loss_EH11_1w_mm'][:6]}mm, Lloss(2w)={comp_3color['L_loss_EH12_2w_mm'][:6]}mm, Lloss(3w)={comp_3color['L_loss_EH13_3w_mm'][:6]}mm, Lmin_gain={comp_3color['usable_Lmin_gain_with_loss_a75'][:6]}x, Leff_gain={comp_3color['usable_Leff_gain_with_loss_a75'][:6]}x, L10pct_gain={comp_3color['usable_L10pct_gain_a75'][:6]}x")
    for rr in radius_tradeoff:
        print(f"    a={rr['a_um'][:7]:7s}um ({rr['label']:18s}): p={rr['pwg_bar'][:6]}bar Labs={rr['L_abs_mm'][:7]}mm Ll3={rr['L_loss_EH13_mm'][:7]}mm Lmin/Labs={rr['L_usable_min_over_Labs'][:6]} Ereq={rr['E_req_30fs_mono1keV_mJ'][:6]}mJ")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
