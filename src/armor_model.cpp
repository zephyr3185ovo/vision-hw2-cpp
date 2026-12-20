#include "armor_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr double kPi = 3.14159265358979323846;

cv::Point2d projectPoint(const cv::Vec3d& P, const TurretGeometry& g) {
    const double z = std::max(1e-6, P[2]);
    return cv::Point2d(g.cx + g.f * P[0] / z,
                       g.cy + g.f * P[1] / z);
}

}  // namespace

std::vector<PlateProjection> projectPlates(const TurretGeometry& g,
                                           double yaw,
                                           bool with_box) {
    std::vector<PlateProjection> out;
    out.reserve(4);
    for (int k = 0; k < 4; ++k) {
        const double a = yaw + k * kPi / 2.0;
        const double y_off = (k % 2 == 0) ? g.height_offset : -g.height_offset;
        const cv::Vec3d C(g.cx_world + g.radius * std::sin(a),
                          g.cy_world + y_off,
                          g.cz + g.radius * std::cos(a));
        const cv::Vec3d n(std::sin(a), 0.0, std::cos(a));
        const cv::Point2d uv = projectPoint(C, g);

        PlateProjection p;
        p.idx = k;
        p.angle = a;
        p.center = C;
        p.normal = n;
        p.u = uv.x;
        p.v = uv.y;
        p.h = g.f * g.bar_h / std::max(1e-6, C[2]);
        p.visible = (n.dot(C) < 0.0 && std::cos(a) < -0.38);

        if (with_box) {
            const cv::Vec3d t(std::cos(a), 0.0, -std::sin(a));
            const cv::Vec3d up(0.0, 1.0, 0.0);
            double min_x = std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            for (double sw : {-0.5, 0.5}) {
                for (double sh : {-0.5, 0.5}) {
                    const cv::Vec3d P = C + sw * g.plate_w * t + sh * g.plate_h * up;
                    const cv::Point2d q = projectPoint(P, g);
                    p.corners.push_back(q);
                    min_x = std::min(min_x, q.x);
                    min_y = std::min(min_y, q.y);
                    max_x = std::max(max_x, q.x);
                    max_y = std::max(max_y, q.y);
                }
            }
            p.box = cv::Rect2d(min_x, min_y, max_x - min_x, max_y - min_y);
        }
        out.push_back(std::move(p));
    }
    return out;
}
