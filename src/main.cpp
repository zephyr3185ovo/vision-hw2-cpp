#include "armor_detection.hpp"
#include "armor_ekf.hpp"
#include "tracker.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

const cv::Scalar GREEN(40, 255, 40);
const cv::Scalar RED(30, 30, 255);
const cv::Scalar CYAN(255, 220, 30);

struct Options {
    bool check = false;
    bool help = false;
    bool image_mode = false;
    std::string image = "test_images/video0_frame00600.jpg";
    std::string out = "results/still_demo.jpg";
    std::string video_dir = "test_videos";
    std::string out_dir = "results";
    int only = -1;
    double gamma = -1.0;
    std::string roi_spec;
    std::vector<int> roi;
};

const char* kVideoNames[2] = {
    "2026-12-09_23-27-42_1796830062206667_0000_g1.avi",
    "2026-12-09_23-25-54_1796829954202061_0000_g1.avi",
};

double percentile(std::vector<double> values, double q) {
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(values.begin(), values.end());
    const double pos = (static_cast<double>(values.size()) - 1.0) * q;
    const int lo = static_cast<int>(std::floor(pos));
    const int hi = static_cast<int>(std::ceil(pos));
    return values[lo] + (values[hi] - values[lo]) * (pos - lo);
}

std::vector<PlateProjection> projectState(const cv::Mat& state,
                                          const TurretGeometry& g,
                                          double dt) {
    TurretGeometry gg = g;
    gg.cx_world = state.at<double>(0) + state.at<double>(3) * dt;
    gg.cy_world = state.at<double>(1) + state.at<double>(4) * dt;
    gg.cz = state.at<double>(2) + state.at<double>(5) * dt;
    const double yaw = state.at<double>(6) + state.at<double>(7) * dt;
    return projectPlates(gg, yaw, true);
}

cv::Mat gammaLut(double gamma) {
    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) {
        const double v = std::pow(i / 255.0, gamma) * 255.0;
        lut.at<uchar>(0, i) = static_cast<uchar>(
            std::min(255.0, std::max(0.0, std::round(v))));
    }
    return lut;
}

void ensureParentDirectory(const std::string& file) {
    const std::filesystem::path p(file);
    const std::filesystem::path parent = p.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

void drawPanel(cv::Mat& frame, int idx, int nframes, double fps,
               int det_count, int matched, double nis,
               const cv::Mat& state) {
    cv::Mat overlay = frame.clone();
    cv::rectangle(overlay, cv::Point(14, 14), cv::Point(720, 192),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.42, frame, 0.58, 0.0, frame);

    const int font = cv::FONT_HERSHEY_SIMPLEX;
    cv::putText(frame, "TASK 2  ARMOR DETECTION + EKF WHOLE-VEHICLE TRACKING",
                cv::Point(30, 42), font, 0.58, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::rectangle(frame, cv::Point(32, 56), cv::Point(58, 74), GREEN, 3);
    cv::putText(frame, "Detected armor plates (current frame)", cv::Point(70, 72),
                font, 0.52, GREEN, 1, cv::LINE_AA);
    cv::rectangle(frame, cv::Point(32, 86), cv::Point(58, 104), RED, 3);
    cv::putText(frame, "EKF predicted plate positions at +0.1 s", cv::Point(70, 102),
                font, 0.52, RED, 1, cv::LINE_AA);
    const double t = idx / fps;
    cv::putText(frame, cv::format("frame %05d/%05d   t=%6.3fs   fps=%.0f",
                                  idx, nframes - 1, t, fps),
                cv::Point(30, 128), font, 0.52, cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    if (std::isfinite(nis)) {
        cv::putText(frame, cv::format("detections=%d   updates=%d   NIS=%.2f",
                                      det_count, matched, nis),
                    cv::Point(30, 152), font, 0.52, cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    } else {
        cv::putText(frame, cv::format("detections=%d   updates=%d   NIS=--",
                                      det_count, matched),
                    cv::Point(30, 152), font, 0.52, cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    }
    double yaw_deg = std::fmod(state.at<double>(6) * 180.0 / CV_PI + 180.0, 360.0);
    if (yaw_deg < 0.0) {
        yaw_deg += 360.0;
    }
    yaw_deg -= 180.0;
    cv::putText(frame,
                cv::format("EKF: X=%5.2fm  Z=%5.2fm  yaw=%7.1fdeg  omega=%6.2frad/s",
                           state.at<double>(0), state.at<double>(2), yaw_deg,
                           state.at<double>(7)),
                cv::Point(30, 176), font, 0.52, CYAN, 1, cv::LINE_AA);
}

struct VideoReport {
    int video_index = 0;
    std::string video;
    TrackMetrics metrics;
    PredictionValidation validation;
};

std::string jsonNumber(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
}

void writeMetricsJson(const std::string& path, const std::vector<VideoReport>& reports) {
    std::ofstream out(path);
    out << "[\n";
    for (size_t r = 0; r < reports.size(); ++r) {
        const VideoReport& rep = reports[r];
        const TrackMetrics& m = rep.metrics;
        const PredictionValidation& pv = rep.validation;
        out << "  {\n";
        out << "    \"video\": \"" << rep.video << "\",\n";
        out << "    \"video_index\": " << rep.video_index << ",\n";
        out << "    \"frames\": " << m.frames << ",\n";
        out << "    \"frames_with_detections\": " << m.frames_with_detections << ",\n";
        out << "    \"detections\": " << m.detections << ",\n";
        out << "    \"accepted_updates\": " << m.accepted_updates << ",\n";
        out << "    \"update_rate\": " << jsonNumber(m.update_rate) << ",\n";
        out << "    \"frame_coverage\": " << jsonNumber(m.frame_coverage) << ",\n";
        out << "    \"loss_frames\": " << m.loss_frames << ",\n";
        out << "    \"mean_nis\": " << jsonNumber(m.mean_nis) << ",\n";
        out << "    \"p95_nis\": " << jsonNumber(m.p95_nis) << ",\n";
        out << "    \"final_center_m\": [" << jsonNumber(m.final_center[0]) << ", "
            << jsonNumber(m.final_center[1]) << ", " << jsonNumber(m.final_center[2]) << "],\n";
        out << "    \"final_yaw_rad\": " << jsonNumber(m.final_yaw) << ",\n";
        out << "    \"final_omega_rad_s\": " << jsonNumber(m.final_omega) << ",\n";
        out << "    \"init_side\": \"" << m.init_side << "\",\n";
        out << "    \"prediction_validation\": {\n";
        out << "      \"samples\": " << pv.samples << ",\n";
        out << "      \"median_center_error_px\": " << jsonNumber(pv.median_center_error_px) << ",\n";
        out << "      \"mean_center_error_px\": " << jsonNumber(pv.mean_center_error_px) << ",\n";
        out << "      \"p90_center_error_px\": " << jsonNumber(pv.p90_center_error_px) << ",\n";
        out << "      \"hit_rate_within_10px\": " << jsonNumber(pv.hit_rate_within_10px) << ",\n";
        out << "      \"hit_rate_within_20px\": " << jsonNumber(pv.hit_rate_within_20px) << "\n";
        out << "    }\n";
        out << "  }" << (r + 1 < reports.size() ? "," : "") << "\n";
    }
    out << "]\n";
}

void writeTracksCsv(const std::string& path,
                    const std::vector<FrameDetections>& records,
                    const TrackResult& res,
                    double fps) {
    std::ofstream out(path);
    out << "frame,time_s,X,Y,Z,vX,vY,vZ,yaw_rad,omega_rad_s,det_count,matched_count,nis\n";
    out << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < records.size(); ++i) {
        const cv::Mat& x = res.states[i];
        out << records[i].frame << "," << (records[i].frame / fps);
        for (int k = 0; k < 8; ++k) {
            out << "," << x.at<double>(k);
        }
        out << "," << res.det_counts[i] << "," << res.matched_counts[i] << ",";
        if (std::isfinite(res.nis[i])) {
            out << res.nis[i];
        }
        out << "\n";
    }
}

VideoReport processVideo(int vi, const Options& opts) {
    const std::string video_path = opts.video_dir + "/" + kVideoNames[vi];
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("cannot open video: " + video_path);
    }
    const double fps = cap.get(cv::CAP_PROP_FPS) > 1.0
        ? cap.get(cv::CAP_PROP_FPS) : 150.0;
    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    std::vector<FrameDetections> records;
    records.reserve(static_cast<size_t>(std::max(1.0, cap.get(cv::CAP_PROP_FRAME_COUNT))));
    cv::Mat frame;
    int idx = 0;
    while (cap.read(frame)) {
        FrameDetections rec;
        rec.frame = idx;
        rec.dets = detectArmors(frame, cv::Rect());
        records.push_back(std::move(rec));
        ++idx;
        if (idx % 1000 == 0) {
            std::cout << "[video" << vi << "] detected " << idx << " frames\n";
        }
    }
    cap.release();
    if (records.empty()) {
        throw std::runtime_error("no frames read from " + video_path);
    }

    const TurretGeometry geom;
    const EKFConfig cfg;
    TrackResult res = trackRecords(records, geom, cfg, fps);
    const int horizon = std::max(1, static_cast<int>(std::lround(fps * 0.1)));
    const PredictionValidation pv = predictionValidation(records, res, geom, horizon);
    const TrackMetrics& m = res.metrics;

    std::cout << "[video" << vi << "] tracking done: init=" << res.init_side
              << " updates=" << m.accepted_updates << "/" << m.detections
              << " loss_frames=" << m.loss_frames
              << " meanNIS=" << m.mean_nis << "\n";
    std::cout << "[video" << vi << "] prediction validation: samples=" << pv.samples
              << " median=" << pv.median_center_error_px
              << " mean=" << pv.mean_center_error_px
              << " p90=" << pv.p90_center_error_px
              << " hit10=" << pv.hit_rate_within_10px
              << " hit20=" << pv.hit_rate_within_20px << "\n";

    std::filesystem::create_directories(opts.out_dir);
    writeTracksCsv(opts.out_dir + "/tracks_video" + std::to_string(vi) + ".csv",
                   records, res, fps);

    // Second pass: draw detections and predictions.
    cv::VideoCapture cap2(video_path);
    if (!cap2.isOpened()) {
        throw std::runtime_error("cannot reopen video: " + video_path);
    }
    const std::string out_mp4 = opts.out_dir + "/video" + std::to_string(vi) + "_armor_ekf.mp4";
    cv::VideoWriter writer(out_mp4, cv::VideoWriter::fourcc('a', 'v', 'c', '1'),
                           fps, cv::Size(width, height));
    if (!writer.isOpened()) {
        writer.open(out_mp4, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    fps, cv::Size(width, height));
    }
    if (!writer.isOpened()) {
        throw std::runtime_error("cannot open output video writer: " + out_mp4);
    }

    const double gamma = opts.gamma >= 0.0 ? opts.gamma : 0.5;
    const cv::Mat lut = gammaLut(gamma);
    const std::vector<int> preview_frames = {300, 600, 900, 1800};
    const int n = static_cast<int>(records.size());
    for (int i = 0; i < n; ++i) {
        if (!cap2.read(frame)) {
            throw std::runtime_error("failed reading frame " + std::to_string(i));
        }
        cv::LUT(frame, lut, frame);
        const auto& dets = records[i].dets;

        // Green: currently detected armor plates.
        for (const auto& d : dets) {
            const cv::Point p1(static_cast<int>(std::lround(d.x1)) - 2,
                               static_cast<int>(std::lround(d.y1)) - 2);
            const cv::Point p2(static_cast<int>(std::lround(d.x2)) + 2,
                               static_cast<int>(std::lround(d.y2)) + 2);
            cv::rectangle(frame, p1, p2, GREEN, 3, cv::LINE_AA);
        }

        // Red: the same physical plate projected +0.1 s ahead.
        const cv::Mat& state = res.states[i];
        const auto cur = projectState(state, geom, 0.0);
        const auto pred = projectState(state, geom, 0.1);
        for (const auto& d : dets) {
            int best_idx = 0;
            double best_dist = std::numeric_limits<double>::infinity();
            for (const auto& p : cur) {
                const double dist = (p.u - d.cx) * (p.u - d.cx)
                                    + (p.v - d.cy) * (p.v - d.cy);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = p.idx;
                }
            }
            if (best_idx < 0 || best_idx >= static_cast<int>(pred.size())) {
                continue;
            }
            const cv::Rect2d& box = pred[best_idx].box;
            const cv::Point p1(static_cast<int>(std::lround(box.x)),
                               static_cast<int>(std::lround(box.y)));
            const cv::Point p2(static_cast<int>(std::lround(box.x + box.width)),
                               static_cast<int>(std::lround(box.y + box.height)));
            cv::rectangle(frame, p1, p2, RED, 3, cv::LINE_AA);
            cv::putText(frame, "+0.1s", cv::Point(p1.x, std::max(14, p1.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.42, RED, 1, cv::LINE_AA);
        }

        drawPanel(frame, i, n, fps, static_cast<int>(dets.size()),
                  res.matched_counts[i], res.nis[i], state);
        writer.write(frame);

        if (std::find(preview_frames.begin(), preview_frames.end(), i) != preview_frames.end()) {
            std::ostringstream name;
            name << opts.out_dir << "/preview_video" << vi << "_f"
                 << std::setw(5) << std::setfill('0') << i << ".jpg";
            cv::imwrite(name.str(), frame,
                        std::vector<int>{cv::IMWRITE_JPEG_QUALITY, 94});
        }
        if (i > 0 && i % 1000 == 0) {
            std::cout << "[video" << vi << "] rendered " << i << "/" << n << " frames\n";
        }
    }
    writer.release();
    cap2.release();

    const auto size = std::filesystem::file_size(out_mp4);
    std::cout << "[video" << vi << "] wrote " << out_mp4
              << " (" << static_cast<double>(size) / 1e6 << " MB)\n";

    VideoReport rep;
    rep.video_index = vi;
    rep.video = kVideoNames[vi];
    rep.metrics = m;
    rep.validation = pv;
    return rep;
}

void composePreviewGrid(const std::string& out_dir) {
    const std::string paths[4] = {
        out_dir + "/preview_video0_f00600.jpg",
        out_dir + "/preview_video0_f01800.jpg",
        out_dir + "/preview_video1_f00600.jpg",
        out_dir + "/preview_video1_f00900.jpg",
    };
    cv::Mat tiles[4];
    for (int i = 0; i < 4; ++i) {
        if (!std::filesystem::exists(paths[i])) {
            return;
        }
        tiles[i] = cv::imread(paths[i]);
        if (tiles[i].empty()) {
            return;
        }
        cv::resize(tiles[i], tiles[i], cv::Size(720, 540), 0, 0, cv::INTER_AREA);
    }
    cv::Mat top, bottom, grid;
    cv::hconcat(tiles[0], tiles[1], top);
    cv::hconcat(tiles[2], tiles[3], bottom);
    cv::vconcat(top, bottom, grid);
    cv::imwrite(out_dir + "/preview_grid.jpg", grid,
                std::vector<int>{cv::IMWRITE_JPEG_QUALITY, 94});
}

int runCheck() {
    std::cout << "OpenCV: " << CV_VERSION << "\n";
    const std::vector<std::string> required = {
        "CMakeLists.txt",
        "README.md",
        "src/main.cpp",
        "src/armor_detection.cpp",
        "src/armor_model.cpp",
        "src/armor_ekf.cpp",
        "src/tracker.cpp",
        "test_images/video0_frame00600.jpg",
        "results/preview_grid.jpg",
        "results/metrics.json",
    };
    bool ok = true;
    for (const auto& p : required) {
        if (!std::filesystem::exists(p)) {
            std::cout << "Missing: " << p << "\n";
            ok = false;
        }
    }
    std::cout << (ok ? "All required submission files are present.\n"
                     : "Submission check failed.\n");
    bool videos = true;
    for (int i = 0; i < 2; ++i) {
        const std::string p = std::string("test_videos/") + kVideoNames[i];
        if (!std::filesystem::exists(p)) videos = false;
    }
    std::cout << "Original videos present in test_videos/: "
              << (videos ? "yes" : "no (only needed for full re-render)") << "\n";
    return ok ? 0 : 1;
}

int runImageMode(const Options& opts) {
    cv::Mat image = cv::imread(opts.image, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "cannot read image: " << opts.image << "\n";
        return 1;
    }
    cv::Rect roi;
    if (!opts.roi.empty()) {
        roi = cv::Rect(opts.roi[0], opts.roi[1], opts.roi[2] - opts.roi[0],
                       opts.roi[3] - opts.roi[1]);
    } else {
        roi = cv::Rect(0, 300, std::min(1440, image.cols), std::min(400, image.rows - 300));
    }
    const auto detections = detectArmors(image, roi);
    const double gamma = opts.gamma >= 0.0 ? opts.gamma : 0.55;
    cv::Mat vis = brightenForDisplay(image, gamma);
    std::vector<std::string> labels;
    for (size_t i = 0; i < detections.size(); ++i) {
        labels.push_back("ARMOR " + std::to_string(i));
    }
    vis = drawDetections(vis, detections, GREEN, 3, labels);
    ensureParentDirectory(opts.out);
    cv::imwrite(opts.out, vis, std::vector<int>{cv::IMWRITE_JPEG_QUALITY, 94});
    std::cout << opts.image << ": detected " << detections.size()
              << " armor plate(s); wrote " << opts.out << "\n";
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        std::cout << "  ARMOR " << i << ": box=(" << d.x1 << "," << d.y1
                  << ")-(" << d.x2 << "," << d.y2 << ") gap=" << d.bar_gap
                  << "px h=" << d.bar_height << "px\n";
    }
    return 0;
}

void printHelp() {
    std::cout
        << "RoboMaster Task 2: armor detection + four-plate EKF + 0.1s prediction\n"
        << "Usage:\n"
        << "  armor_ekf --check\n"
        << "  armor_ekf --image test_images/video0_frame00600.jpg --out results/still_demo.jpg\n"
        << "  armor_ekf --video-dir test_videos --out-dir results [--only 0|1] [--gamma 0.5]\n"
        << "Options:\n"
        << "  --check              self-check environment and deliverables\n"
        << "  --image <path>       run detector on a still image\n"
        << "  --out <path>         output path for still image mode\n"
        << "  --video-dir <dir>    directory containing the two source .avi files\n"
        << "  --out-dir <dir>      output directory for videos/previews/metrics\n"
        << "  --only <0|1>         render only one video\n"
        << "  --gamma <value>      display gamma (default: 0.5 videos, 0.55 still)\n"
        << "  --roi x1 y1 x2 y2    optional detection ROI for still image mode\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + name);
            }
            return argv[++i];
        };
        try {
            if (a == "--check") {
                opts.check = true;
            } else if (a == "--help" || a == "-h") {
                opts.help = true;
            } else if (a == "--image") {
                opts.image_mode = true;
                opts.image = need(a);
            } else if (a == "--out") {
                opts.out = need(a);
            } else if (a == "--video-dir") {
                opts.video_dir = need(a);
            } else if (a == "--out-dir") {
                opts.out_dir = need(a);
            } else if (a == "--only") {
                opts.only = std::stoi(need(a));
            } else if (a == "--gamma") {
                opts.gamma = std::stod(need(a));
            } else if (a == "--roi") {
                for (int k = 0; k < 4; ++k) {
                    opts.roi.push_back(std::stoi(need(a)));
                }
            } else if (a == "--crf") {
                (void)need(a);  // accepted for compatibility; OpenCV chooses encoding quality
            } else {
                std::cerr << "unknown argument: " << a << "\n";
                printHelp();
                return 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "argument error: " << e.what() << "\n";
            return 2;
        }
    }

    try {
        if (opts.help) {
            printHelp();
            return 0;
        }
        if (opts.check) {
            return runCheck();
        }
        if (opts.image_mode) {
            return runImageMode(opts);
        }

        std::vector<VideoReport> reports;
        for (int vi = 0; vi < 2; ++vi) {
            if (opts.only >= 0 && vi != opts.only) continue;
            reports.push_back(processVideo(vi, opts));
        }
        std::filesystem::create_directories(opts.out_dir);
        writeMetricsJson(opts.out_dir + "/metrics.json", reports);
        std::cout << "metrics -> " << opts.out_dir + "/metrics.json\n";
        composePreviewGrid(opts.out_dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
