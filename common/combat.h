#pragma once

#include "world.h"

#include <algorithm>
#include <glm/glm.hpp>
#include <limits>

namespace akill {

inline glm::vec3 aimDirection(float yaw, float pitch) {
    return glm::vec3(std::cos(pitch) * std::sin(yaw),
                     std::sin(pitch),
                     -std::cos(pitch) * std::cos(yaw));
}

// Slab-method ray vs AABB. Returns hit distance, or -1.0f on miss.
inline float rayAABB(const glm::vec3& origin, const glm::vec3& dir,
                     const AABB& box, float maxDist) {
    float tmin = 0.0f;
    float tmax = maxDist;
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(dir[axis]) < 1e-8f) {
            if (origin[axis] < box.min[axis] || origin[axis] > box.max[axis])
                return -1.0f;
        } else {
            float inv = 1.0f / dir[axis];
            float t1 = (box.min[axis] - origin[axis]) * inv;
            float t2 = (box.max[axis] - origin[axis]) * inv;
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax) return -1.0f;
        }
    }
    return tmin;
}

} // namespace akill
