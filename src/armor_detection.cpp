#include "armor_detection.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <tuple>

namespace {

struct PairScore {
    int i = 0;
    int j = 0;
    double score = 0.0;
    double gap = 0.0;
    double avg_h = 0.0;
};

// Returns true when two LED bars are geometrically compatible with one armor.
bool pairScore(const LightBar& a_in, const LightBar& b_in, PairScore& out) {
    const LightBar* pa = &a_in;
    const LightBar* pb = &b_in;
    if (pa->cx > pb->cx) {
        std::swap(pa, pb);
    }
    const LightBar& a = *pa;
    const LightBar& b = *pb;

    const double avg_h = 0.5 * (a.h + b.h);
    const double gap = b.cx - a.cx;
    if (gap <= 10.0) {
        return false;
    }
    const double ratio = gap / std::max(avg_h, 1.0);
    if (ratio < 0.78 || ratio > 2.75) {
        return false;
    }
    const double dy = std::abs(a.cy - b.cy) / std::max(avg_h, 1.0);
    const double dh = std::abs(a.h - b.h) / std::max(avg_h, 1.0);
    if (dy > 0.30 || dh > 0.28) {
        return false;
    }
    const double slope = std::abs(b.cy - a.cy) / gap;
    if (slope > 0.38) {
        return false;
    }
    out.score = 2.0 - 0.55 * std::abs(ratio - 1.75) - 1.6 * dy
                - 0.9 * dh - 0.6 * slope;
    out.gap = gap;
    out.avg_h = avg_h;
    return true;
}

std::vector<std::tuple<int, int, double>>
bestMatching(const std::vector<LightBar>& bars, int max_plates) {
    const int n = static_cast<int>(bars.size());
    std::vector<PairScore> candidates;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            PairScore p;
            if (pairScore(bars[i], bars[j], p)) {
                p.i = i;
                p.j = j;
                candidates.push_back(p);
            }
        }
    }

    double best_rank = 0.0;
    std::vector<std::tuple<int, int, double>> best;
    std::vector<bool> used(n, false);
    std::vector<std::tuple<int, int, double>> chosen;

    std::function<void(int, double)> rec = [&](int start, double total) {
        const double rank = total + 0.35 * static_cast<double>(chosen.size());
        if (rank > best_rank) {
            best_rank = rank;
            best = chosen;
        }
        if (static_cast<int>(chosen.size()) >= max_plates) {
            return;
        }
        for (int k = start; k < static_cast<int>(candidates.size()); ++k) {
            const PairScore& p = candidates[k];
            if (used[p.i] || used[p.j]) {
                continue;
            }
            used[p.i] = true;
            used[p.j] = true;
            chosen.emplace_back(p.i, p.j, p.score);
            rec(k + 1, total + p.score);
            chosen.pop_back();
            used[p.i] = false;
            used[p.j] = false;
        }
    };
    rec(0, 0.0);
    return best;
}

}  // namespace

std::vector<LightBar> detectLightBars(const cv::Mat& frame_bgr,
                                      const cv::Rect& roi) {
    cv::Rect area_rect = roi.empty()
        ? cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows)
        : (roi & cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows));
    if (area_rect.width <= 0 || area_rect.height <= 0) {
        return {};
    }
    const cv::Mat area = frame_bgr(area_rect);
    const int x0 = area_rect.x;
    const int y0 = area_rect.y;

    std::vector<cv::Mat> channels;
    cv::split(area, channels);
    const cv::Mat& b8 = channels[0];
    const cv::Mat& g8 = channels[1];
    const cv::Mat& r8 = channels[2];
    cv::Mat b16, g16, r16;
    b8.convertTo(b16, CV_16S);
    g8.convertTo(g16, CV_16S);
    r8.convertTo(r16, CV_16S);

    cv::Mat diff_br;
    cv::subtract(b16, r16, diff_br);
    cv::Mat diff_bg;
    cv::subtract(b16, g16, diff_bg);

    cv::Mat mask = (b16 > 135) & (diff_br > 55);
    mask &= (diff_bg > 15);
    mask &= (r16 < 155);
    mask &= (g16 < 235);

    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);

    std::vector<LightBar> bars;
    for (int i = 1; i < n; ++i) {
        const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        const int y = stats.at<int>(i, cv::CC_STAT_TOP);
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        const int a = stats.at<int>(i, cv::CC_STAT_AREA);
        if (a < 45 || a > 1600) {
            continue;
        }
        if (h < 22 || h > 56) {
            continue;
        }
        if (w < 4 || w > 30) {
            continue;
        }
        const double aspect = h / static_cast<double>(std::max(w, 1));
        if (aspect < 1.35 || aspect > 8.0) {
            continue;
        }
        if (a / static_cast<double>(w * h) < 0.32) {
            continue;
        }
        if (h / static_cast<double>(std::max(1, area_rect.height)) < 0.012) {
            continue;
        }
        LightBar bar;
        bar.x = x + x0;
        bar.y = y + y0;
        bar.w = w;
        bar.h = h;
        bar.cx = centroids.at<double>(i, 0) + x0;
        bar.cy = centroids.at<double>(i, 1) + y0;
        bar.area = a;
        bars.push_back(bar);
    }

    std::stable_sort(bars.begin(), bars.end(),
                     [](const LightBar& a, const LightBar& b) { return a.cx < b.cx; });
    return bars;
}

std::vector<ArmorDetection> detectArmors(const cv::Mat& frame_bgr,
                                         const cv::Rect& roi,
                                         int max_plates) {
    const std::vector<LightBar> bars = detectLightBars(frame_bgr, roi);
    if (bars.size() < 2) {
        return {};
    }
    const auto pairs = bestMatching(bars, max_plates);
    std::vector<ArmorDetection> detections;
    detections.reserve(pairs.size());
    for (const auto& pair : pairs) {
        const int i = std::get<0>(pair);
        const int j = std::get<1>(pair);
        const LightBar* pa = &bars[i];
        const LightBar* pb = &bars[j];
        if (pa->cx > pb->cx) {
            std::swap(pa, pb);
        }
        const LightBar& a = *pa;
        const LightBar& b = *pb;
        const double avg_h = 0.5 * (a.h + b.h);
        const double pad_x = 0.36 * avg_h;
        const double pad_y = 0.20 * avg_h;
        ArmorDetection d;
        d.x1 = std::min(a.x, b.x) - pad_x;
        d.x2 = std::max(a.x + a.w, b.x + b.w) + pad_x;
        d.y1 = std::min(a.y, b.y) - pad_y;
        d.y2 = std::max(a.y + a.h, b.y + b.h) + pad_y;
        d.cx = 0.5 * (d.x1 + d.x2);
        d.cy = 0.5 * (d.y1 + d.y2);
        d.bar_gap = std::abs(b.cx - a.cx);
        d.bar_height = avg_h;
        d.left = a;
        d.right = b;
        d.score = std::get<2>(pair);
        detections.push_back(d);
    }
    std::stable_sort(detections.begin(), detections.end(),
                     [](const ArmorDetection& a, const ArmorDetection& b) {
                         return a.cx < b.cx;
                     });
    return detections;
}

cv::Mat brightenForDisplay(const cv::Mat& frame_bgr, double gamma) {
    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) {
        const double v = std::pow(i / 255.0, gamma) * 255.0;
        lut.at<uchar>(0, i) = static_cast<uchar>(std::min(255.0, std::max(0.0, std::round(v))));
    }
    cv::Mat out;
    cv::LUT(frame_bgr, lut, out);
    return out;
}

cv::Mat drawDetections(const cv::Mat& frame_bgr,
                       const std::vector<ArmorDetection>& detections,
                       const cv::Scalar& color,
                       int thickness,
                       const std::vector<std::string>& labels) {
    cv::Mat out = frame_bgr.clone();
    for (size_t k = 0; k < detections.size(); ++k) {
        const ArmorDetection& d = detections[k];
        const cv::Point p1(static_cast<int>(std::lround(d.x1)),
                           static_cast<int>(std::lround(d.y1)));
        const cv::Point p2(static_cast<int>(std::lround(d.x2)),
                           static_cast<int>(std::lround(d.y2)));
        cv::rectangle(out, p1, p2, color, thickness, cv::LINE_AA);
        const std::string text = (k < labels.size()) ? labels[k] : "ARMOR";
        const double scale = 0.60;
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 2, &baseline);
        const int tx = std::max(0, std::min(out.cols - ts.width - 4,
                                            static_cast<int>(std::lround(d.x1))));
        const int ty = std::max(ts.height + 4,
                                static_cast<int>(std::lround(d.y1)) - 5);
        cv::rectangle(out, cv::Point(tx, ty - ts.height - 4),
                      cv::Point(tx + ts.width + 4, ty + 2), color, cv::FILLED);
        cv::putText(out, text, cv::Point(tx + 2, ty - 1),
                    cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
    }
    return out;
}
