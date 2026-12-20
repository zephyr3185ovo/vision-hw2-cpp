#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

struct LightBar {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    double cx = 0.0;
    double cy = 0.0;
    int area = 0;
};

struct ArmorDetection {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double bar_gap = 0.0;
    double bar_height = 0.0;
    LightBar left;
    LightBar right;
    double score = 0.0;
};

// Detect saturated blue LED bars.  roi may be empty for a full-frame search.
std::vector<LightBar> detectLightBars(const cv::Mat& frame_bgr,
                                      const cv::Rect& roi = cv::Rect());

// Pair LED bars into complete armor plates (two bars per armor).
std::vector<ArmorDetection> detectArmors(const cv::Mat& frame_bgr,
                                         const cv::Rect& roi = cv::Rect(),
                                         int max_plates = 2);

cv::Mat brightenForDisplay(const cv::Mat& frame_bgr, double gamma = 0.55);

cv::Mat drawDetections(const cv::Mat& frame_bgr,
                       const std::vector<ArmorDetection>& detections,
                       const cv::Scalar& color = cv::Scalar(40, 255, 40),
                       int thickness = 2,
                       const std::vector<std::string>& labels = {});
