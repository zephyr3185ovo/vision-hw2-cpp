#pragma once

#include "armor_detection.hpp"
#include "armor_model.hpp"

#include <opencv2/opencv.hpp>

#include <limits>
#include <string>
#include <utility>
#include <vector>

struct EKFConfig {
    double dt = 1.0 / 150.0;
    double sigma_u = 3.5;
    double sigma_v = 2.5;
    double sigma_h = 0.9;
    double sigma_gap = 6.0;
    double q_trans = 0.25;
    double q_alpha = 0.1;
    double gate_chi2 = 60.0;
    double assoc_sigma_u = 7.0;
    double assoc_sigma_v = 5.0;
    double assoc_sigma_h = 1.8;
    double assoc_sigma_gap = 12.0;
};

struct InitCandidate {
    cv::Mat state;
    double a = 0.0;
    int k = 0;
    std::string side;
};

// Eight-state EKF:
//   x = [X, Y, Z, vX, vY, vZ, yaw, omega]^T
// Whole-vehicle measurement per visible plate: [u, v, h, gap].
class ArmorEKF {
public:
    ArmorEKF(const TurretGeometry& geom = TurretGeometry(),
             const EKFConfig& config = EKFConfig());

    void measurement(const cv::Mat& state, int k, cv::Mat& z, double& facing) const;
    cv::Mat jacobian(const cv::Mat& state, int k) const;
    double gapForPlateCentre(double Cx, double Cz, double a) const;
    std::vector<InitCandidate> initCandidates(const ArmorDetection& det,
                                              double omega = -7.4) const;
    void setState(const cv::Mat& state,
                  double pos_sigma = 0.03,
                  double vel_sigma = 0.5,
                  double yaw_sigma = 0.08,
                  double omega_sigma = 1.5);
    cv::Mat initFromDetection(const ArmorDetection& det,
                              double omega = -7.4,
                              double yaw_override = std::numeric_limits<double>::quiet_NaN(),
                              int offset_sign = 1);
    void predict(double dt = -1.0);
    std::vector<std::pair<int, int>> associate(const std::vector<ArmorDetection>& dets) const;
    int update(const std::vector<ArmorDetection>& dets);
    std::vector<PlateProjection> project(double dt = 0.0, bool with_box = true) const;
    cv::Mat predictState(double dt = 0.1) const;

    TurretGeometry g;
    EKFConfig cfg;
    cv::Mat x;
    cv::Mat P;
    bool initialized = false;
    double last_nis = 0.0;
    int updates = 0;
    int misses = 0;
};
