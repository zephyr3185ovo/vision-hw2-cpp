#pragma once

#include <opencv2/opencv.hpp>

#include <vector>

// Camera-frame four-plate turret geometry.
// Camera coordinates follow OpenCV: +X right, +Y down, +Z forward.
struct TurretGeometry {
    double f = 1000.0;
    double cx = 720.0;
    double cy = 540.0;
    double cx_world = 0.0734;
    double cy_world = -0.1586;
    double cz = 1.7408;
    double radius = 0.21065;
    double height_offset = 0.03024;
    double plate_w = 0.185;
    double plate_h = 0.084;
    double bar_h = 0.060;
    double led_gap = 0.135;
};

struct PlateProjection {
    int idx = 0;
    double angle = 0.0;
    cv::Vec3d center;
    cv::Vec3d normal;
    double u = 0.0;
    double v = 0.0;
    double h = 0.0;
    bool visible = false;
    cv::Rect2d box;
    std::vector<cv::Point2d> corners;
};

// Project all four plates for the given whole-vehicle yaw.
std::vector<PlateProjection> projectPlates(const TurretGeometry& g,
                                           double yaw,
                                           bool with_box = true);
