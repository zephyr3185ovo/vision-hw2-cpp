#include "tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct CandidateScore {
    int loss = 0;
    int updates = 0;
    double mean_nis = 1e9;
};

bool scoreLess(const CandidateScore& a, const CandidateScore& b) {
    if (a.loss != b.loss) return a.loss < b.loss;
    if (a.updates != b.updates) return a.updates > b.updates;
    return a.mean_nis < b.mean_nis;
}

CandidateScore evaluateCandidate(const std::vector<FrameDetections>& records,
                                 const TurretGeometry& geom,
                                 const EKFConfig& cfg,
                                 const InitCandidate& cand,
                                 int frame_limit,
                                 double fps,
                                 ArmorEKF& out_ekf) {
    ArmorEKF ekf(geom, cfg);
    ekf.setState(cand.state, 0.03, 0.5, 0.05, 0.2);
    int updates = 0;
    int loss = 0;
    int last_frame = -1;
    std::vector<double> nis;
    const int limit = std::min(frame_limit, static_cast<int>(records.size()));
    for (int i = 0; i < limit; ++i) {
        const FrameDetections& rec = records[i];
        if (last_frame >= 0) {
            ekf.predict((rec.frame - last_frame) / fps);
        }
        last_frame = rec.frame;
        const int n = rec.dets.empty() ? 0 : ekf.update(rec.dets);
        updates += n;
        if (!rec.dets.empty() && n > 0) {
            nis.push_back(ekf.last_nis);
        } else if (!rec.dets.empty()) {
            ++loss;
        }
    }
    CandidateScore score;
    score.loss = loss;
    score.updates = updates;
    if (nis.empty()) {
        score.mean_nis = 1e9;
    } else {
        double s = 0.0;
        for (double v : nis) s += v;
        score.mean_nis = s / static_cast<double>(nis.size());
    }
    out_ekf = ekf;
    return score;
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const double pos = (static_cast<double>(v.size()) - 1.0) * q;
    const int lo = static_cast<int>(std::floor(pos));
    const int hi = static_cast<int>(std::ceil(pos));
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

}  // namespace

TrackResult trackRecords(const std::vector<FrameDetections>& records,
                         const TurretGeometry& geom,
                         const EKFConfig& cfg,
                         double fps,
                         double omega0,
                         bool auto_init,
                         int init_frames) {
    if (records.empty()) {
        throw std::runtime_error("no frames in video");
    }
    int first_idx = -1;
    for (size_t i = 0; i < records.size(); ++i) {
        if (!records[i].dets.empty()) {
            first_idx = static_cast<int>(i);
            break;
        }
    }
    if (first_idx < 0) {
        throw std::runtime_error("no detections in video");
    }

    ArmorEKF ekf(geom, cfg);
    const ArmorDetection& first = records[first_idx].dets[0];
    const auto cands = ekf.initCandidates(first, omega0);
    std::string side = "default";
    if (cands.empty()) {
        ekf.initFromDetection(first, omega0);
    } else {
        InitCandidate best = cands.front();
        if (auto_init) {
            bool have_best = false;
            CandidateScore best_score;
            for (const auto& cand : cands) {
                ArmorEKF tmp;
                const CandidateScore score = evaluateCandidate(
                    records, geom, cfg, cand, init_frames, fps, tmp);
                if (!have_best || scoreLess(score, best_score)) {
                    have_best = true;
                    best_score = score;
                    best = cand;
                }
            }
        } else {
            bool found = false;
            for (const auto& cand : cands) {
                if (cand.side == "future") {
                    best = cand;
                    found = true;
                    break;
                }
            }
            if (!found) best = cands.front();
        }
        ekf.setState(best.state, 0.03, 0.5, 0.05, 0.2);
        side = best.side;
    }

    TrackResult result;
    const int n = static_cast<int>(records.size());
    result.states.reserve(n);
    result.pred_states.reserve(n);
    result.det_counts.resize(n);
    result.matched_counts.resize(n);
    result.nis.assign(n, std::numeric_limits<double>::quiet_NaN());

    int last_frame = -1;
    for (int i = 0; i < n; ++i) {
        const FrameDetections& rec = records[i];
        if (last_frame >= 0) {
            ekf.predict((rec.frame - last_frame) / fps);
        }
        last_frame = rec.frame;
        const int nupd = rec.dets.empty() ? 0 : ekf.update(rec.dets);
        result.det_counts[i] = static_cast<int>(rec.dets.size());
        result.matched_counts[i] = nupd;
        if (nupd > 0) {
            result.nis[i] = ekf.last_nis;
        } else if (!rec.dets.empty()) {
            result.loss_frames.push_back(i);
        }
        result.states.push_back(ekf.x.clone());
        result.pred_states.push_back(ekf.predictState(0.1));
    }

    TrackMetrics metrics;
    metrics.frames = n;
    metrics.frames_with_detections = 0;
    metrics.detections = 0;
    metrics.accepted_updates = 0;
    std::vector<double> accepted_nis;
    for (int i = 0; i < n; ++i) {
        if (result.det_counts[i] > 0) ++metrics.frames_with_detections;
        metrics.detections += result.det_counts[i];
        metrics.accepted_updates += result.matched_counts[i];
        if (std::isfinite(result.nis[i])) {
            accepted_nis.push_back(result.nis[i]);
        }
    }
    metrics.update_rate = metrics.detections > 0
        ? static_cast<double>(metrics.accepted_updates) / metrics.detections : 0.0;
    int matched_frames = 0;
    for (int v : result.matched_counts) {
        if (v > 0) ++matched_frames;
    }
    metrics.frame_coverage = metrics.frames_with_detections > 0
        ? static_cast<double>(matched_frames) / metrics.frames_with_detections : 0.0;
    metrics.loss_frames = static_cast<int>(result.loss_frames.size());
    if (accepted_nis.empty()) {
        metrics.mean_nis = std::numeric_limits<double>::quiet_NaN();
        metrics.p95_nis = std::numeric_limits<double>::quiet_NaN();
    } else {
        double s = 0.0;
        for (double v : accepted_nis) s += v;
        metrics.mean_nis = s / static_cast<double>(accepted_nis.size());
        metrics.p95_nis = percentile(accepted_nis, 0.95);
    }
    metrics.final_center[0] = ekf.x.at<double>(0);
    metrics.final_center[1] = ekf.x.at<double>(1);
    metrics.final_center[2] = ekf.x.at<double>(2);
    metrics.final_yaw = ekf.x.at<double>(6);
    metrics.final_omega = ekf.x.at<double>(7);
    metrics.init_side = side;

    result.ekf = ekf;
    result.init_side = side;
    result.metrics = metrics;
    return result;
}

PredictionValidation predictionValidation(const std::vector<FrameDetections>& records,
                                           const TrackResult& result,
                                           const TurretGeometry& geom,
                                           int horizon,
                                           double min_facing) {
    std::vector<double> errors;
    const int n = static_cast<int>(records.size());
    for (int i = 0; i + horizon < n; ++i) {
        const cv::Mat& x = result.states[i];
        TurretGeometry g = geom;
        g.cx_world = x.at<double>(0) + x.at<double>(3) * 0.1;
        g.cy_world = x.at<double>(1) + x.at<double>(4) * 0.1;
        g.cz = x.at<double>(2) + x.at<double>(5) * 0.1;
        const double yaw = x.at<double>(6) + x.at<double>(7) * 0.1;
        const auto plates = projectPlates(g, yaw);
        std::vector<PlateProjection> preds;
        for (const auto& p : plates) {
            const double a = yaw + p.idx * kPi / 2.0;
            if (p.visible && std::cos(a) < -min_facing) {
                preds.push_back(p);
            }
        }
        const auto& actual = records[i + horizon].dets;
        if (preds.empty() || actual.empty()) {
            continue;
        }
        for (const auto& p : preds) {
            double best_dist = std::numeric_limits<double>::infinity();
            bool found = false;
            for (const auto& d : actual) {
                const bool parity_ok = (d.cy < 440.0) == ((p.idx % 2) == 1);
                if (!parity_ok) continue;
                const double dist = (d.cx - p.u) * (d.cx - p.u)
                                    + (d.cy - p.v) * (d.cy - p.v);
                if (dist < best_dist) {
                    best_dist = dist;
                    found = true;
                }
            }
            if (found) {
                errors.push_back(std::sqrt(best_dist));
            }
        }
    }
    PredictionValidation pv;
    pv.samples = static_cast<int>(errors.size());
    if (errors.empty()) {
        return pv;
    }
    double s = 0.0;
    int hit10 = 0;
    int hit20 = 0;
    for (double e : errors) {
        s += e;
        if (e <= 10.0) ++hit10;
        if (e <= 20.0) ++hit20;
    }
    pv.mean_center_error_px = s / errors.size();
    pv.median_center_error_px = percentile(errors, 0.5);
    pv.p90_center_error_px = percentile(errors, 0.9);
    pv.hit_rate_within_10px = static_cast<double>(hit10) / errors.size();
    pv.hit_rate_within_20px = static_cast<double>(hit20) / errors.size();
    return pv;
}
