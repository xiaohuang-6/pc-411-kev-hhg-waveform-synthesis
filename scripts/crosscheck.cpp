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
    // Exact unconstrained-mean (DC-offset allowed) L^2 check: f*_DC(u) = 3u - 1 on u = th/(2pi) in [0,1]
    double dc_m = 0.0, dc_e = 0.0, dc_v = 0.0, dc_x = 0.0;
    const double tp = 2.0 * PI;
    const double hdc = tp / static_cast<double>(M);
    for (int i = 0; i <= M; ++i) {
        double w = (i == 0 || i == M) ? (hdc / 3.0) : ((i % 2 == 1) ? (4.0 * hdc / 3.0) : (2.0 * hdc / 3.0));
        double th = static_cast<double>(i) * hdc;
        double f = 3.0 * (th / tp) - 1.0;
        dc_m += f * w;
        dc_e += f * f * w;
        dc_v += -f * w;
        dc_x += -(tp - th) * f * w;
    }
    std::cout << std::setprecision(15)
              << "T1_L2_EXACT=" << (4.0 * PI * PI / 9.0)
              << " V2=" << (v_int * v_int)
              << " MEAN_ERR=" << mean_err
              << " RMS_ERR=" << rms_err
              << " DISP_ERR=" << disp_err
              << " T1_L2_DC_EXACT=" << (PI * PI)
              << " DC_V2=" << (dc_v * dc_v)
              << " DC_MEAN=" << (dc_m / tp)
              << " DC_RMS_ERR=" << std::abs(dc_e / tp - 1.0)
              << " DC_DISP_ERR=" << std::abs(dc_x) << "\n";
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
              << " T2_MONO_ERMS_3P9=" << (0.5 * (lo + hi));
    // Independent C++17 check of reviewer's 1w+2w example: f = sqrt(2)*(sqrt(0.94)*cos(t) - sqrt(0.06)*sin(2t))
    constexpr double Eh_eV = 27.211386245988;
    constexpr double Ip_He = 24.587389011;
    double erms_mono = 0.5 * (lo + hi);
    auto f_ex1 = [](double th) { return std::sqrt(2.0) * (std::sqrt(0.94) * std::cos(th) - std::sqrt(0.06) * std::sin(2.0 * th)); };
    auto a_ex1 = [](double th) { return -std::sqrt(2.0) * (std::sqrt(0.94) * std::sin(th) + 0.5 * std::sqrt(0.06) * std::cos(2.0 * th)); };
    auto x_ex1 = [](double th) { return std::sqrt(2.0) * (std::sqrt(0.94) * std::cos(th) - 0.25 * std::sqrt(0.06) * std::sin(2.0 * th)); };
    auto eta_ex1 = [&](double E_rms) {
        const int nq = 240;
        double dt = 2.0 * PI / (w_au * nq);
        double s = 0.0;
        for (int j = 0; j < nq; ++j) s += he_adk_au(E_rms * std::abs(f_ex1(2.0 * PI * j / nq))) * dt;
        return 1.0 - std::exp(-s);
    };
    double elo = 0.02, ehi = 0.25;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (elo + ehi);
        if (eta_ex1(mid) < 0.5 * eta_c) elo = mid; else ehi = mid;
    }
    double erms_ex1 = 0.5 * (elo + ehi);
    double urms_ex1 = (erms_ex1 * erms_ex1 / (2.0 * w_au * w_au)) * Eh_eV;
    // Exact 360-pt birth scan + bisection first return for max K(ti)
    double kmax_ex1 = 0.0;
    for (int i = 0; i < 360; ++i) {
        double ti = 2.0 * PI * i / 360.0;
        if (std::abs(f_ex1(ti)) < 1e-3) continue;
        double ai = a_ex1(ti), xi = x_ex1(ti);
        double pt = ti + 0.04, pd = x_ex1(pt) - xi - ai * 0.04;
        for (int j = 1; j <= 160; ++j) {
            double ct = ti + 0.04 + (2.0 * PI - 0.04) * j / 160.0;
            double cd = x_ex1(ct) - xi - ai * (ct - ti);
            if ((pd < 0.0 && cd >= 0.0) || (pd >= 0.0 && cd < 0.0)) {
                double ta = pt, tb = ct, dta = pd;
                for (int bi = 0; bi < 45; ++bi) {
                    double tm = 0.5 * (ta + tb);
                    double dm = x_ex1(tm) - xi - ai * (tm - ti);
                    if ((dta < 0.0 && dm < 0.0) || (dta >= 0.0 && dm >= 0.0)) { ta = tm; dta = dm; } else { tb = tm; }
                }
                double tr = 0.5 * (ta + tb);
                double kv = std::pow(a_ex1(tr) - ai, 2);
                if (kv > kmax_ex1) kmax_ex1 = kv;
                break;
            }
            pt = ct; pd = cd;
        }
    }
    double cut_ex1_ev = kmax_ex1 * urms_ex1 + Ip_He;
    (void)erms_mono;
    std::cout << " T2_EX1_ERMS=" << erms_ex1 << " T2_EX1_CUT_EV=" << cut_ex1_ev << "\n";

    // T2 Revision 2 independent finite-band short-trajectory integral B([950, 1050] eV) via GL4
    auto band_short_100 = [&](const std::vector<std::pair<int, std::pair<double, double>>>& cs) {
        auto f_fn = [&](double th) {
            double v = 0.0;
            for (const auto& c : cs) v += std::sqrt(2.0) * (c.second.first * std::cos(c.first * th) + c.second.second * std::sin(c.first * th));
            return v;
        };
        auto a_fn = [&](double th) {
            double v = 0.0;
            for (const auto& c : cs) v += -std::sqrt(2.0) * (c.second.first * std::sin(c.first * th) - c.second.second * std::cos(c.first * th)) / c.first;
            return v;
        };
        auto x_fn = [&](double th) {
            double v = 0.0;
            for (const auto& c : cs) v += std::sqrt(2.0) * (c.second.first * std::cos(c.first * th) + c.second.second * std::sin(c.first * th)) / (c.first * c.first);
            return v;
        };
        auto eta_fn = [&](double erms) {
            const int nq = 240;
            double dt = 2.0 * PI / (w_au * nq);
            double s = 0.0;
            for (int j = 0; j < nq; ++j) s += he_adk_au(erms * std::abs(f_fn(2.0 * PI * j / nq))) * dt;
            return 1.0 - std::exp(-s);
        };
        double a0 = 0.02, b0 = 0.25;
        for (int it = 0; it < 70; ++it) {
            double mid = 0.5 * (a0 + b0);
            if (eta_fn(mid) < 0.5 * eta_c) a0 = mid; else b0 = mid;
        }
        double erms = 0.5 * (a0 + b0);
        double urms_ev = (erms * erms / (2.0 * w_au * w_au)) * Eh_eV;
        auto first_ret = [&](double ti, double& tau_out, double& e_out) {
            if (std::abs(f_fn(ti)) < 1e-4) return false;
            double ai = a_fn(ti), xi = x_fn(ti);
            double pt = ti + 0.04, pd = x_fn(pt) - xi - ai * 0.04;
            for (int j = 1; j <= 80; ++j) {
                double ct = ti + 0.04 + (2.0 * PI - 0.04) * j / 80.0;
                double cd = x_fn(ct) - xi - ai * (ct - ti);
                if ((pd < 0.0 && cd >= 0.0) || (pd >= 0.0 && cd < 0.0)) {
                    double ta = pt, tb = ct, dta = pd;
                    for (int bi = 0; bi < 40; ++bi) {
                        double tm = 0.5 * (ta + tb);
                        double dm = x_fn(tm) - xi - ai * (tm - ti);
                        if ((dta < 0.0 && dm < 0.0) || (dta >= 0.0 && dm >= 0.0)) { ta = tm; dta = dm; } else { tb = tm; }
                    }
                    double tr = 0.5 * (ta + tb);
                    tau_out = tr - ti;
                    double kv = std::pow(a_fn(tr) - ai, 2);
                    e_out = kv * urms_ev + Ip_He;
                    return true;
                }
                pt = ct; pd = cd;
            }
            return false;
        };
        const int Ns = 720;
        std::vector<double> fv(Ns), tv(Ns, -1.0), ev(Ns, -1.0);
        for (int i = 0; i < Ns; ++i) {
            double ti = 2.0 * PI * i / Ns;
            fv[i] = f_fn(ti);
            first_ret(ti, tv[i], ev[i]);
        }
        const double E1 = 950.0, E2 = 1050.0;
        const double glx[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
        const double glw[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
        auto eval_e = [&](double tt) { double tg = 0.0, eg = -1.0; first_ret(tt, tg, eg); return eg; };
        auto bisect_e = [&](double ta, double tb, double target, double ea) {
            double lo = ta, hi = tb, elo = ea;
            for (int it = 0; it < 36; ++it) {
                double mid = 0.5 * (lo + hi);
                double em = eval_e(mid);
                if ((elo < target && em < target) || (elo > target && em > target)) { lo = mid; elo = em; } else { hi = mid; }
            }
            return 0.5 * (lo + hi);
        };
        auto find_peak = [&](double ta, double tb) {
            const double phi = 0.5 * (std::sqrt(5.0) - 1.0);
            double a = ta, b = tb, c = b - phi * (b - a), d = a + phi * (b - a);
            double fc = eval_e(c), fd = eval_e(d);
            for (int it = 0; it < 36; ++it) {
                if (fc < fd) { a = c; c = d; fc = fd; d = a + phi * (b - a); fd = eval_e(d); }
                else { b = d; d = c; fd = fc; c = b - phi * (b - a); fc = eval_e(c); }
            }
            return 0.5 * (a + b);
        };
        auto gl4_int = [&](double ta, double tb) {
            if (tb <= ta) return 0.0;
            double um = 0.5 * (ta + tb), du = 0.5 * (tb - ta), seg = 0.0;
            for (int g = 0; g < 4; ++g) {
                double tt = um + du * glx[g];
                double tg = 0.0, eg = 0.0;
                if (first_ret(tt, tg, eg)) {
                    seg += glw[g] * (he_adk_au(erms * std::abs(f_fn(tt))) / w_au) * std::pow(tg / (2.0 * PI), -3.0);
                }
            }
            return seg * du;
        };
        double tot = 0.0;
        const double dth = 2.0 * PI / Ns;
        for (int i = 0; i < Ns; ++i) {
            int j = (i + 1) % Ns;
            if (ev[i] < 0.0 || ev[j] < 0.0 || fv[i] * fv[j] <= 0.0 || std::abs(tv[j] - tv[i]) > 1.2) continue;
            double t0 = 2.0 * PI * i / Ns;
            double t1 = t0 + dth;
            int im = (i - 1 + Ns) % Ns;
            int jp = (i + 2) % Ns;
            bool is_peak = (ev[im] >= 0.0 && ev[jp] >= 0.0 && ev[i] >= ev[im] && ev[j] >= ev[jp]);
            double sa = t0, sb = t1, ea = ev[i], eb = ev[j];
            if (is_peak) {
                double tp = find_peak(t0, t1);
                sa = tp; ea = eval_e(tp);
            } else if (!(eb < ea)) {
                continue;  // skip long branch
            }
            if (ea <= E1 || eb >= E2) continue;
            double lo_t = sa, hi_t = sb;
            if (ea > E2 && eb < E2) lo_t = bisect_e(sa, sb, E2, ea);
            if (ea > E1 && eb < E1) hi_t = bisect_e(sa, sb, E1, ea);
            tot += gl4_int(lo_t, hi_t);
        }
        return tot * urms_ev / (E2 - E1);
    };
    auto make_2c = [](int m, double r, double phi) {
        double a1 = std::sqrt(1.0 - r), am = std::sqrt(r);
        return std::vector<std::pair<int, std::pair<double, double>>>{{1, {a1, 0.0}}, {m, {am * std::cos(phi), -am * std::sin(phi)}}};
    };
    double b100_mono = band_short_100({{1, {1.0, 0.0}}});
    double b100_ex1 = band_short_100(make_2c(2, 0.06, PI / 2.0));
    double b100_d0525 = band_short_100(make_2c(2, 0.0525, 1.7436960207));
    double b100_opt13 = band_short_100(make_2c(3, 0.15, 1.5 * PI));
    std::cout << "T2_MONO_B100=" << b100_mono
              << " T2_EX1_B100_RAT=" << (b100_ex1 / b100_mono)
              << " T2_D0525_B100_RAT=" << (b100_d0525 / b100_mono)
              << " T2_OPT13_B100_RAT=" << (b100_opt13 / b100_mono) << "\n";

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
    // Exact Marcatili power 1/e attenuation lengths at 3.9 um, a = 75 um with nu(lam/m)
    auto lloss_mm = [&](double lam_um_m, double um) {
        double nu_m = fused_silica_n(lam_um_m);
        double mf_m = (nu_m * nu_m + 1.0) / std::sqrt(nu_m * nu_m - 1.0);
        double lm = lam_um_m * 1e-6;
        return (4.0 * PI * PI * a_m * a_m * a_m) / (um * um * lm * lm * mf_m) * 1000.0;
    };
    double ll1_mm = lloss_mm(3.9, u11);
    double ll2_mm = lloss_mm(3.9 / 2.0, u12);
    double ll3_mm = lloss_mm(3.9 / 3.0, u13);
    // Midpoint f_mid (using exact neutral-shifted f22/f33 solved directly here via bisection)
    auto dk_mix_39 = [&](int m, double um, double ff) {
        double pwg_f = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (4.0 * PI * PI * dalpha * (1.0 - ff) * a_m * a_m);
        double rho_f = pwg_f / (K_B * T_ROOM);
        double dn_m = he_dn_stp(3.9 / static_cast<double>(m));
        double dk_wg_m = (lam_m / (4.0 * PI * a_m * a_m)) * (static_cast<double>(m) * u11 * u11 - um * um / static_cast<double>(m));
        double dk_at_m = (static_cast<double>(m) * w / C_LIGHT) * (dn_m - dn) * (rho_f / LOSCHMIDT) * (1.0 - ff * eta_c);
        double dk_fe_m = (static_cast<double>(m) - 1.0 / static_cast<double>(m)) * (rho_f * ff * eta_c * E_CHARGE * E_CHARGE) / (2.0 * EPS0 * MASS_E * C_LIGHT * w);
        return dk_wg_m + dk_at_m + dk_fe_m;
    };
    auto solve_flock = [&](int m, double um) {
        double a0 = 0.01, b0 = 0.99;
        for (int it = 0; it < 80; ++it) {
            double mid = 0.5 * (a0 + b0);
            if (dk_mix_39(m, um, mid) < 0.0) a0 = mid; else b0 = mid;
        }
        return 0.5 * (a0 + b0);
    };
    double f_mid = 0.5 * (solve_flock(2, u12) + solve_flock(3, u13));
    double pwg_mid = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (4.0 * PI * PI * dalpha * (1.0 - f_mid) * a_m * a_m);
    double Labs_mid_mm = (K_B * T_ROOM) / (pwg_mid * SIGMA_HE_1KEV) * 1000.0;
    double a_min_ll3_Labs_um = 75.0 * (Labs_mid_mm / ll3_mm);
    std::cout << "T5_U11=" << u11 << " T5_U12=" << u12 << " T5_U13=" << u13
              << " T5_R2=" << R2 << " T5_R3=" << R3
              << " T5_F22=" << f22 << " T5_F33=" << f33
              << " T5_LL1_MM=" << ll1_mm << " T5_LL2_MM=" << ll2_mm << " T5_LL3_MM=" << ll3_mm
              << " T5_LABS_MID_MM=" << Labs_mid_mm << " T5_AMIN_LL3_UM=" << a_min_ll3_Labs_um << "\n";
    return 0;
}
