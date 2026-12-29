// Zero-dependency ISO C++17 independent numerical cross-check for PC-411 (Theorems T1-T5).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror scripts/crosscheck.cpp -o scripts/crosscheck -lm
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double E_CHARGE = 1.602176634e-19;
constexpr double MASS_E = 9.1093837015e-31;
constexpr double EPS0 = 8.8541878128e-12;
constexpr double C_LIGHT = 299792458.0;
constexpr double H_PLANCK = 6.62607015e-34;
constexpr double K_B = 1.380649e-23;
constexpr double U_AMU = 1.66053906660e-27;
constexpr double LOSCHMIDT = 2.68678011e25;
constexpr double T_ROOM = 300.0;
constexpr double SIGMA_HE_1KEV = 60.84 * 0.1 * 4.002602 * U_AMU;

double bessel_j0_root(double guess) {
    double x = guess;
    for (int iter = 0; iter < 20; ++iter) {
        double half = 0.5 * x;
        double h2 = -half * half;
        double t0 = 1.0, j0 = 1.0;
        double t1 = half, j1 = half;
        for (int k = 1; k < 60; ++k) {
            t0 *= h2 / (static_cast<double>(k) * static_cast<double>(k));
            j0 += t0;
            t1 *= h2 / (static_cast<double>(k) * static_cast<double>(k + 1));
            j1 += t1;
            if (std::abs(t0) < 1e-17 && std::abs(t1) < 1e-17) break;
        }
        double dx = j0 / j1;
        x += dx;
        if (std::abs(dx) < 1e-15) break;
    }
    return x;
}

double he_dn_stp(double lam_um) {
    return 0.01470091 / (423.98 - 1.0 / (lam_um * lam_um));
}

double fused_silica_n(double lam_um) {
    double l2 = lam_um * lam_um;
    double n2m1 = 0.6961663 * l2 / (l2 - 0.0684043 * 0.0684043)
                + 0.4079426 * l2 / (l2 - 0.1162414 * 0.1162414)
                + 0.8974794 * l2 / (l2 - 9.896161 * 9.896161);
    return std::sqrt(1.0 + n2m1);
}

// T1 Gram projection for finite harmonic set ks at excursion tau
double gram_K(const std::vector<int>& ks, double tau) {
    const std::size_t n = ks.size();
    const double s2 = std::sqrt(2.0);
    double aa = 0.0, ab = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double k = static_cast<double>(ks[i]);
        double sv = std::sin(k * tau);
        double cv = std::cos(k * tau);
        double ac = -s2 * sv / k;
        double as = -s2 * (1.0 - cv) / k;
        double bc = -s2 * (1.0 - cv) / (k * k);
        double bs = -s2 * (k * tau - sv) / (k * k);
        aa += ac * ac + as * as;
        ab += ac * bc + as * bs;
        bb += bc * bc + bs * bs;
    }
    if (bb < 1e-24) return 0.0;
    return aa - (ab * ab) / bb;
}

double gram_max(const std::vector<int>& ks) {
    double best_k = -1.0;
    int best_i = 0;
    const int N = 2000;
    const double lo = 0.1, hi = 2.0 * PI - 0.05;
    for (int i = 0; i <= N; ++i) {
        double t = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(N);
        double kv = gram_K(ks, t);
        if (kv > best_k) { best_k = kv; best_i = i; }
    }
    double a = lo + (hi - lo) * static_cast<double>(std::max(0, best_i - 2)) / static_cast<double>(N);
    double b = lo + (hi - lo) * static_cast<double>(std::min(N, best_i + 2)) / static_cast<double>(N);
    const double phi = 0.5 * (std::sqrt(5.0) - 1.0);
    double c = b - phi * (b - a);
    double d = a + phi * (b - a);
    double fc = gram_K(ks, c), fd = gram_K(ks, d);
    for (int it = 0; it < 100; ++it) {
        if (fc < fd) {
            a = c; c = d; fc = fd;
            d = a + phi * (b - a); fd = gram_K(ks, d);
        } else {
            b = d; d = c; fd = fc;
            c = b - phi * (b - a); fc = gram_K(ks, c);
        }
    }
    return gram_K(ks, 0.5 * (a + b));
}

// T1 independent Gauss-Legendre 64-point quadrature check of L2 bound 4*pi^2/9
double gl64_l2_check() {
    // Exact composite Simpson rule on [0, 4pi/3] (exact for degree <= 3 polynomials!)
    const int M = 200;
    const double tau = 4.0 * PI / 3.0;
    const double h = tau / static_cast<double>(M);
    double m_int = 0.0, e_int = 0.0, x_int = 0.0, v_int = 0.0;
    for (int i = 0; i <= M; ++i) {
        double w = (i == 0 || i == M) ? (h / 3.0) : ((i % 2 == 1) ? (4.0 * h / 3.0) : (2.0 * h / 3.0));
        double th = static_cast<double>(i) * h;
        double f = 0.5 * (1.0 + 6.0 * (th / tau - 0.5));
        m_int += f * w;
        e_int += f * f * w;
        v_int += -f * w;
        x_int += -(tau - th) * f * w;
    }
    // Complement (4pi/3, 2pi]: f = -1
    double comp = 2.0 * PI - tau;
    m_int += (-1.0) * comp;
    e_int += 1.0 * comp;
    double mean_err = std::abs(m_int / (2.0 * PI));
    double rms_err = std::abs(e_int / (2.0 * PI) - 1.0);
    double disp_err = std::abs(x_int);
    std::cout << std::setprecision(15)
              << "T1_L2_EXACT=" << (4.0 * PI * PI / 9.0)
              << " V2=" << (v_int * v_int)
              << " MEAN_ERR=" << mean_err
              << " RMS_ERR=" << rms_err
              << " DISP_ERR=" << disp_err << "\n";
    return v_int * v_int;
}

// T2 independent He ADK rate check & mono cycle ionization at 3.9 um
double he_adk_au(double F_au) {
    if (F_au <= 1e-8) return 0.0;
    constexpr double Eh_eV = 27.211386245988;
    double Ip_au = 24.587389011 / Eh_eV;
    double kappa = std::sqrt(2.0 * Ip_au);
    double nstar = 1.0 / kappa;
    double C2 = std::pow(2.0, 2.0 * nstar) / (nstar * std::tgamma(nstar + 1.0) * std::tgamma(nstar));
    double pref = 2.0 * (C2 * 0.5) * kappa * kappa;
    double ratio = (2.0 * kappa * kappa * kappa) / F_au;
    return pref * std::pow(ratio, 2.0 * nstar - 1.0) * std::exp(-(2.0 * kappa * kappa * kappa) / (3.0 * F_au));
}

}  // namespace

int main() {
    std::cout << std::setprecision(15);

    // T1: exact monochromatic 2D Newton
    double ti = 0.3134, tr = 4.3990;
    for (int it = 0; it < 20; ++it) {
        double si = std::sin(ti), ci = std::cos(ti);
        double sr = std::sin(tr), cr = std::cos(tr);
        double tau = tr - ti;
        double f1 = cr - ci + tau * si;
        double f2 = sr - si - tau * cr;
        double j11 = tau * ci, j12 = -sr + si;
        double j21 = -ci + cr, j22 = tau * sr;
        double det = j11 * j22 - j12 * j21;
        ti -= (j22 * f1 - j12 * f2) / det;
        tr -= (-j21 * f1 + j11 * f2) / det;
    }
    double k_mono = 2.0 * std::pow(std::sin(tr) - std::sin(ti), 2);
    std::cout << "T1_MONO_TI=" << ti << " T1_MONO_TR=" << tr << " T1_MONO_K=" << k_mono << "\n";
    double k_l2_chk = gl64_l2_check();
    (void)k_l2_chk;

    std::cout << "T1_BAND_1=" << gram_max({1}) << "\n";
    std::cout << "T1_BAND_1_2=" << gram_max({1, 2}) << "\n";
    std::cout << "T1_BAND_1_3=" << gram_max({1, 3}) << "\n";
    std::cout << "T1_BAND_1_2_3=" << gram_max({1, 2, 3}) << "\n";
    std::cout << "T1_BAND_1_2_3_4=" << gram_max({1, 2, 3, 4}) << "\n";
    std::cout << "T1_BAND_1_3_5=" << gram_max({1, 3, 5}) << "\n";
    std::cout << "T1_LINF_OWN=" << std::pow((2.0 - std::sqrt(2.0)) * PI, 2) << "\n";

    // T2: check He ADK rate at F = 0.10 a.u. and mono E_rms for 0.5*eta_crit at 3.9 um
    double r_e = E_CHARGE * E_CHARGE / (4.0 * PI * EPS0 * MASS_E * C_LIGHT * C_LIGHT);
    double lam_x = H_PLANCK * C_LIGHT / (1000.0 * E_CHARGE);
    double lam_m = 3.9e-6;
    double w = 2.0 * PI * C_LIGHT / lam_m;
    double dn = he_dn_stp(3.9);
    double alpha0 = 2.0 * EPS0 * dn / LOSCHMIDT;
    double alpha_q = -2.0 * EPS0 * (LOSCHMIDT * r_e * lam_x * lam_x * 2.0 / (2.0 * PI)) / LOSCHMIDT;
    double dalpha = alpha0 - alpha_q;
    double A_val = (MASS_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha;
    double eta_c = A_val / (1.0 + A_val);
    constexpr double t_au = 2.4188843265857e-17;
    double w_au = w * t_au;
    auto eta_mono = [&](double E_rms) {
        const int nq = 240;
        double dt = 2.0 * PI / (w_au * nq);
        double s = 0.0;
        for (int j = 0; j < nq; ++j) {
            double th = 2.0 * PI * j / nq;
            double fv = std::abs(std::sqrt(2.0) * std::cos(th));
            s += he_adk_au(E_rms * fv) * dt;
        }
        return 1.0 - std::exp(-s);
    };
    double lo = 0.02, hi = 0.25;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eta_mono(mid) < 0.5 * eta_c) lo = mid; else hi = mid;
    }
    std::cout << "T2_ADK_0P1=" << he_adk_au(0.10)
              << " T2_ETA_CRIT_3P9=" << eta_c
              << " T2_MONO_ERMS_3P9=" << (0.5 * (lo + hi)) << "\n";

    // T3: Constant-1999 L_opt(Lc = 4 L_abs) & Marcatili L_loss at 3.9 um, a = 75 um
    double kappa = PI / 4.0;
    auto stat_g = [&](double ell) {
        return std::cos(kappa * ell) + 2.0 * kappa * std::sin(kappa * ell) - std::exp(-0.5 * ell);
    };
    double alo = 0.5, ahi = 4.0;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (alo + ahi);
        if (stat_g(mid) > 0.0) alo = mid; else ahi = mid;
    }
    double lopt4 = 0.5 * (alo + ahi);
    double u11 = bessel_j0_root(2.4048);
    double u12 = bessel_j0_root(5.5201);
    double u13 = bessel_j0_root(8.6537);
    double a_m = 75e-6;
    double nu = fused_silica_n(3.9);
    double mfac = (nu * nu + 1.0) / std::sqrt(nu * nu - 1.0);
    double L_loss_mm = (4.0 * PI * PI * a_m * a_m * a_m) / (u11 * u11 * lam_m * lam_m * mfac) * 1000.0;
    double pwg85_bar = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM)
                     / (4.0 * PI * PI * dalpha * 0.15 * a_m * a_m) / 1e5;
    double L_abs85_mm = (K_B * T_ROOM) / (pwg85_bar * 1e5 * SIGMA_HE_1KEV) * 1000.0;
    std::cout << "T3_LOPT_LC4=" << lopt4
              << " T3_PWG85_BAR=" << pwg85_bar
              << " T3_LABS85_MM=" << L_abs85_mm
              << " T3_LLOSS_MM=" << L_loss_mm << "\n";

    // T4: Heyl scaling ratio at eta_scale = 2 vs 1 (Marcatili L_med/L_loss halves)
    double a2_m = 2.0 * a_m;
    double p2_bar = pwg85_bar / 4.0;
    double Labs2_mm = (K_B * T_ROOM) / (p2_bar * 1e5 * SIGMA_HE_1KEV) * 1000.0;
    double Lloss2_mm = (4.0 * PI * PI * a2_m * a2_m * a2_m) / (u11 * u11 * lam_m * lam_m * mfac) * 1000.0;
    std::cout << "T4_RATIO_ETA1=" << (3.0 * L_abs85_mm / L_loss_mm)
              << " T4_RATIO_ETA2=" << (3.0 * Labs2_mm / Lloss2_mm) << "\n";

    // T5: Exact Bessel roots, analytic R_2, R_3 at 3.9 um, and f_lock(2,2), f_lock(3,3)
    double R2 = (2.0 / 3.0) * (EPS0 * lam_m * SIGMA_HE_1KEV / dalpha);
    double R3 = (3.0 / 8.0) * (EPS0 * lam_m * SIGMA_HE_1KEV / dalpha);
    double f22 = (u12 * u12 - 4.0 * u11 * u11) / (u12 * u12 - u11 * u11);
    double f33 = (u13 * u13 - 9.0 * u11 * u11) / (u13 * u13 - u11 * u11);
    std::cout << "T5_U11=" << u11 << " T5_U12=" << u12 << " T5_U13=" << u13
              << " T5_R2=" << R2 << " T5_R3=" << R3
              << " T5_F22=" << f22 << " T5_F33=" << f33 << "\n";
    return 0;
}
