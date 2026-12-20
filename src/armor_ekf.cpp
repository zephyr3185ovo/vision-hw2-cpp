#include "armor_ekf.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

ArmorEKF::ArmorEKF(const TurretGeometry& geom, const EKFConfig& config)
    : g(geom), cfg(config) {
    x = cv::Mat::zeros(8, 1, CV_64F);
    P = cv::Mat::eye(8, 8, CV_64F);
}

void ArmorEKF::measurement(const cv::Mat& state, int k, cv::Mat& z, double& facing) const {
    const double X = state.at<double>(0);
    const double Y = state.at<double>(1);
    const double Z = state.at<double>(2);
    const double yaw = state.at<double>(6);
    const double a = yaw + k * kPi / 2.0;
    const double yoff = (k % 2 == 0) ? g.height_offset : -g.height_offset;

    const cv::Vec3d C(X + g.radius * std::sin(a),
                      Y + yoff,
                      Z + g.radius * std::cos(a));
    const double zz = std::max(1e-6, C[2]);
    const double u = g.cx + g.f * C[0] / zz;
    const double v = g.cy + g.f * C[1] / zz;
    const double h = g.f * g.bar_h / zz;

    const cv::Vec3d t(std::cos(a), 0.0, -std::sin(a));
    const cv::Vec3d P1 = C + 0.5 * g.led_gap * t;
    const cv::Vec3d P2 = C - 0.5 * g.led_gap * t;
    const double u1 = g.cx + g.f * P1[0] / std::max(1e-6, P1[2]);
    const double u2 = g.cx + g.f * P2[0] / std::max(1e-6, P2[2]);
    const double gap = std::abs(u1 - u2);

    z = cv::Mat(4, 1, CV_64F);
    z.at<double>(0) = u;
    z.at<double>(1) = v;
    z.at<double>(2) = h;
    z.at<double>(3) = gap;
    facing = std::cos(a);
}

cv::Mat ArmorEKF::jacobian(const cv::Mat& state, int k) const {
    cv::Mat zp, H(4, 8, CV_64F, cv::Scalar(0.0));
    double f = 0.0;
    measurement(state, k, zp, f);
    const double eps[8] = {1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4, 1e-4};
    for (int j = 0; j < 8; ++j) {
        cv::Mat xp = state.clone();
        cv::Mat xm = state.clone();
        xp.at<double>(j) += eps[j];
        xm.at<double>(j) -= eps[j];
        cv::Mat z1, z2;
        double fc = 0.0;
        measurement(xp, k, z1, fc);
        measurement(xm, k, z2, fc);
        for (int row = 0; row < 4; ++row) {
            H.at<double>(row, j) = (z1.at<double>(row) - z2.at<double>(row)) / (2.0 * eps[j]);
        }
    }
    return H;
}

double ArmorEKF::gapForPlateCentre(double Cx, double Cz, double a) const {
    const cv::Vec3d C(Cx, 0.0, Cz);
    const cv::Vec3d t(std::cos(a), 0.0, -std::sin(a));
    const cv::Vec3d P1 = C + 0.5 * g.led_gap * t;
    const cv::Vec3d P2 = C - 0.5 * g.led_gap * t;
    const double u1 = g.cx + g.f * P1[0] / std::max(1e-6, P1[2]);
    const double u2 = g.cx + g.f * P2[0] / std::max(1e-6, P2[2]);
    return std::abs(u1 - u2);
}

std::vector<InitCandidate> ArmorEKF::initCandidates(const ArmorDetection& det,
                                                    double omega) const {
    const double v_mid = g.cy + g.f * g.cy_world / std::max(1e-6, g.cz - g.radius);
    const bool low = det.cy > v_mid;
    const int k = low ? 0 : 1;
    const double cz = g.f * g.bar_h / std::max(1e-6, det.bar_height);
    const double Cx = (det.cx - g.cx) * cz / g.f;
    const double Cy = (det.cy - g.cy) * cz / g.f;

    std::vector<double> roots;
    const std::pair<double, double> ranges[2] = {
        {kPi - 1.30, kPi - 1e-5},
        {kPi + 1e-5, kPi + 1.30},
    };
    for (const auto& range : ranges) {
        const double lo = range.first;
        const double hi = range.second;
        const int n = 261;
        std::vector<double> aa(n);
        std::vector<double> dd(n);
        for (int i = 0; i < n; ++i) {
            aa[i] = lo + (hi - lo) * static_cast<double>(i) / (n - 1);
            dd[i] = gapForPlateCentre(Cx, cz, aa[i]) - det.bar_gap;
        }
        for (int i = 0; i < n - 1; ++i) {
            if (dd[i] == 0.0) {
                roots.push_back(aa[i]);
            } else if (dd[i] * dd[i + 1] < 0.0) {
                double a = aa[i];
                double b = aa[i + 1];
                double fa = dd[i];
                for (int it = 0; it < 100; ++it) {
                    const double mid = 0.5 * (a + b);
                    const double fm = gapForPlateCentre(Cx, cz, mid) - det.bar_gap;
                    if (fa * fm <= 0.0) {
                        b = mid;
                    } else {
                        a = mid;
                        fa = fm;
                    }
                }
                roots.push_back(0.5 * (a + b));
            }
        }
    }

    std::vector<InitCandidate> out;
    for (double a : roots) {
        const double yaw = a - k * kPi / 2.0;
        const double X = Cx - g.radius * std::sin(a);
        const double Y = Cy - ((k % 2 == 0) ? g.height_offset : -g.height_offset);
        const double Z = cz - g.radius * std::cos(a);
        InitCandidate cand;
        cand.state = cv::Mat(8, 1, CV_64F);
        cand.state.at<double>(0) = X;
        cand.state.at<double>(1) = Y;
        cand.state.at<double>(2) = Z;
        cand.state.at<double>(3) = 0.0;
        cand.state.at<double>(4) = 0.0;
        cand.state.at<double>(5) = 0.0;
        cand.state.at<double>(6) = yaw;
        cand.state.at<double>(7) = omega;
        cand.a = a;
        cand.k = k;
        cand.side = (a > kPi) ? "future" : "past";
        out.push_back(cand);
    }
    return out;
}

void ArmorEKF::setState(const cv::Mat& state, double pos_sigma, double vel_sigma,
                        double yaw_sigma, double omega_sigma) {
    x = state.clone();
    P = cv::Mat::zeros(8, 8, CV_64F);
    for (int i = 0; i < 3; ++i) {
        P.at<double>(i, i) = pos_sigma * pos_sigma;
        P.at<double>(i + 3, i + 3) = vel_sigma * vel_sigma;
    }
    P.at<double>(6, 6) = yaw_sigma * yaw_sigma;
    P.at<double>(7, 7) = omega_sigma * omega_sigma;
    initialized = true;
}

cv::Mat ArmorEKF::initFromDetection(const ArmorDetection& det, double omega,
                                    double yaw_override, int offset_sign) {
    const double v_mid = g.cy + g.f * g.cy_world / std::max(1e-6, g.cz - g.radius);
    const bool low = det.cy > v_mid;
    const int k = low ? 0 : 1;
    double yaw = 0.0;
    double a = 0.0;
    if (!std::isfinite(yaw_override)) {
        const double ratio = det.bar_gap / std::max(1e-6, det.bar_height);
        const double cos_mag = std::min(1.0, std::max(0.0, ratio * g.bar_h / g.led_gap));
        const double delta = std::acos(cos_mag);
        a = kPi + (offset_sign >= 0 ? 1.0 : -1.0) * delta;
        yaw = a - k * kPi / 2.0;
    } else {
        yaw = yaw_override;
        a = yaw + k * kPi / 2.0;
    }
    const double cz = g.f * g.bar_h / std::max(1e-6, det.bar_height);
    const double Cx = (det.cx - g.cx) * cz / g.f;
    const double Cy = (det.cy - g.cy) * cz / g.f;
    const double X = Cx - g.radius * std::sin(a);
    const double Y = Cy - ((k % 2 == 0) ? g.height_offset : -g.height_offset);
    const double Z = cz - g.radius * std::cos(a);
    x = cv::Mat(8, 1, CV_64F);
    x.at<double>(0) = X;
    x.at<double>(1) = Y;
    x.at<double>(2) = Z;
    x.at<double>(3) = 0.0;
    x.at<double>(4) = 0.0;
    x.at<double>(5) = 0.0;
    x.at<double>(6) = yaw;
    x.at<double>(7) = omega;
    P = cv::Mat::zeros(8, 8, CV_64F);
    const double diag[8] = {0.04 * 0.04, 0.04 * 0.04, 0.06 * 0.06,
                            0.5 * 0.5, 0.5 * 0.5, 0.8 * 0.8,
                            0.20 * 0.20, 2.0 * 2.0};
    for (int i = 0; i < 8; ++i) {
        P.at<double>(i, i) = diag[i];
    }
    initialized = true;
    return x;
}

void ArmorEKF::predict(double dt) {
    if (!initialized) {
        return;
    }
    if (dt < 0.0) {
        dt = cfg.dt;
    }
    cv::Mat F = cv::Mat::eye(8, 8, CV_64F);
    F.at<double>(0, 3) = dt;
    F.at<double>(1, 4) = dt;
    F.at<double>(2, 5) = dt;
    F.at<double>(6, 7) = dt;
    x = F * x;

    cv::Mat Q = cv::Mat::zeros(8, 8, CV_64F);
    const double q = cfg.q_trans;
    for (int i = 0; i < 3; ++i) {
        Q.at<double>(i, i) += q * dt * dt * dt / 3.0;
        Q.at<double>(i, i + 3) += q * dt * dt / 2.0;
        Q.at<double>(i + 3, i) += q * dt * dt / 2.0;
        Q.at<double>(i + 3, i + 3) += q * dt;
    }
    const double qa = cfg.q_alpha;
    Q.at<double>(6, 6) += qa * dt * dt * dt / 3.0;
    Q.at<double>(6, 7) += qa * dt * dt / 2.0;
    Q.at<double>(7, 6) += qa * dt * dt / 2.0;
    Q.at<double>(7, 7) += qa * dt;

    P = F * P * F.t() + Q;
}

std::vector<std::pair<int, int>>
ArmorEKF::associate(const std::vector<ArmorDetection>& dets) const {
    if (dets.empty()) {
        return {};
    }
    cv::Mat pred(4, 4, CV_64F);
    double facing[4] = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k) {
        cv::Mat z;
        double fc = 0.0;
        measurement(x, k, z, fc);
        for (int j = 0; j < 4; ++j) {
            pred.at<double>(k, j) = z.at<double>(j);
        }
        facing[k] = fc;
    }

    const int n = static_cast<int>(dets.size());
    std::vector<std::vector<double>> cost(n, std::vector<double>(4, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 4; ++k) {
            const double du = (dets[i].cx - pred.at<double>(k, 0)) / cfg.assoc_sigma_u;
            const double dv = (dets[i].cy - pred.at<double>(k, 1)) / cfg.assoc_sigma_v;
            const double dh = (dets[i].bar_height - pred.at<double>(k, 2)) / cfg.assoc_sigma_h;
            const double dg = (dets[i].bar_gap - pred.at<double>(k, 3)) / cfg.assoc_sigma_gap;
            const double pen = 500.0 * std::pow(std::max(0.0, facing[k] - 0.10), 2.0);
            cost[i][k] = du * du + dv * dv + dh * dh + dg * dg + pen;
        }
    }

    // The detector emits at most two complete plates.  Brute-force the small
    // rectangular assignment problem: choose distinct plate indices per row.
    std::vector<int> assignment(n, -1), best(n, -1);
    std::vector<bool> used(4, false);
    double best_total = std::numeric_limits<double>::infinity();
    std::function<void(int, double)> rec = [&](int row, double total) {
        if (row == n) {
            if (total < best_total) {
                best_total = total;
                best = assignment;
            }
            return;
        }
        for (int k = 0; k < 4; ++k) {
            if (used[k]) {
                continue;
            }
            used[k] = true;
            assignment[row] = k;
            rec(row + 1, total + cost[row][k]);
            used[k] = false;
        }
    };
    if (n <= 4) {
        rec(0, 0.0);
    } else {
        return {};
    }

    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < n; ++i) {
        const int k = best[i];
        if (k >= 0 && cost[i][k] < 100.0) {
            pairs.emplace_back(i, k);
        }
    }
    return pairs;
}

int ArmorEKF::update(const std::vector<ArmorDetection>& dets) {
    if (!initialized || dets.empty()) {
        return 0;
    }
    const auto pairs = associate(dets);
    int n_upd = 0;
    cv::Mat R = cv::Mat::zeros(4, 4, CV_64F);
    R.at<double>(0, 0) = cfg.sigma_u * cfg.sigma_u;
    R.at<double>(1, 1) = cfg.sigma_v * cfg.sigma_v;
    R.at<double>(2, 2) = cfg.sigma_h * cfg.sigma_h;
    R.at<double>(3, 3) = cfg.sigma_gap * cfg.sigma_gap;

    for (const auto& pr : pairs) {
        const int i = pr.first;
        const int k = pr.second;
        const ArmorDetection& d = dets[i];
        cv::Mat z(4, 1, CV_64F);
        z.at<double>(0) = d.cx;
        z.at<double>(1) = d.cy;
        z.at<double>(2) = d.bar_height;
        z.at<double>(3) = d.bar_gap;
        cv::Mat zp;
        double fc = 0.0;
        measurement(x, k, zp, fc);
        const cv::Mat H = jacobian(x, k);
        cv::Mat S = H * P * H.t() + R;
        cv::Mat Sinv;
        const double det = cv::invert(S, Sinv, cv::DECOMP_LU);
        if (det == 0.0) {
            continue;
        }
        const cv::Mat r = z - zp;
        const cv::Mat nis_mat = r.t() * Sinv * r;
        const double nis = nis_mat.at<double>(0, 0);
        last_nis = nis;
        if (nis > cfg.gate_chi2) {
            continue;
        }
        const cv::Mat K = P * H.t() * Sinv;
        x = x + K * r;
        const cv::Mat I = cv::Mat::eye(8, 8, CV_64F);
        const cv::Mat IKH = I - K * H;
        P = IKH * P * IKH.t() + K * R * K.t();
        ++updates;
        ++n_upd;
    }
    if (n_upd < static_cast<int>(dets.size())) {
        misses += static_cast<int>(dets.size()) - n_upd;
    }
    return n_upd;
}

std::vector<PlateProjection> ArmorEKF::project(double dt, bool with_box) const {
    TurretGeometry gg = g;
    gg.cx_world = x.at<double>(0) + x.at<double>(3) * dt;
    gg.cy_world = x.at<double>(1) + x.at<double>(4) * dt;
    gg.cz = x.at<double>(2) + x.at<double>(5) * dt;
    const double yaw = x.at<double>(6) + x.at<double>(7) * dt;
    return projectPlates(gg, yaw, with_box);
}

cv::Mat ArmorEKF::predictState(double dt) const {
    cv::Mat out = x.clone();
    out.at<double>(0) += x.at<double>(3) * dt;
    out.at<double>(1) += x.at<double>(4) * dt;
    out.at<double>(2) += x.at<double>(5) * dt;
    out.at<double>(6) += x.at<double>(7) * dt;
    return out;
}
