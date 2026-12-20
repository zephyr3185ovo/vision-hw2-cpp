#pragma once

#include "armor_ekf.hpp"

#include <string>
#include <vector>

struct FrameDetections {
    int frame = 0;
    std::vector<ArmorDetection> dets;
};

struct TrackMetrics {
    int frames = 0;
    int frames_with_detections = 0;
    int detections = 0;
    int accepted_updates = 0;
    double update_rate = 0.0;
    double frame_coverage = 0.0;
    int loss_frames = 0;
    double mean_nis = 0.0;
    double p95_nis = 0.0;
    double final_center[3] = {0.0, 0.0, 0.0};
    double final_yaw = 0.0;
    double final_omega = 0.0;
    std::string init_side;
};

struct TrackResult {
    ArmorEKF ekf;
    std::vector<cv::Mat> states;
    std::vector<cv::Mat> pred_states;
    std::vector<int> det_counts;
    std::vector<int> matched_counts;
    std::vector<double> nis;
    std::vector<int> loss_frames;
    std::string init_side;
    TrackMetrics metrics;
};

struct PredictionValidation {
    int samples = 0;
    double median_center_error_px = 0.0;
    double mean_center_error_px = 0.0;
    double p90_center_error_px = 0.0;
    double hit_rate_within_10px = 0.0;
    double hit_rate_within_20px = 0.0;
};

TrackResult trackRecords(const std::vector<FrameDetections>& records,
                         const TurretGeometry& geom = TurretGeometry(),
                         const EKFConfig& cfg = EKFConfig(),
                         double fps = 150.0,
                         double omega0 = -7.4,
                         bool auto_init = true,
                         int init_frames = 90);

PredictionValidation predictionValidation(const std::vector<FrameDetections>& records,
                                           const TrackResult& result,
                                           const TurretGeometry& geom,
                                           int horizon = 15,
                                           double min_facing = 0.55);
