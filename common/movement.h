#pragma once

#include "protocol.h"
#include "world.h"

#include <algorithm>
#include <glm/glm.hpp>

namespace akill {

constexpr float PLAYER_RADIUS = 0.35f;
constexpr float PLAYER_HEIGHT = 1.8f;
constexpr float EYE_OFFSET    = 0.7f;
constexpr float CROUCH_EYE    = 0.25f;

struct PlayerBody {
    glm::vec3 pos;
    glm::vec3 vel{0.0f};
    float yaw = 0.0f, pitch = 0.0f;
    bool onGround = false;
    bool crouch = false;
};

// Deterministic spawns spread across Erangel's named locations.
inline glm::vec3 spawnPosition(const World& w, uint32_t id) {
    const auto& pois = w.pois();
    if (pois.empty()) return glm::vec3(512.0f, 20.0f, 490.0f);
    const POI& p = pois[id % pois.size()];
    float angle = float(id) * 2.39996f;
    int sx = int(p.x + std::cos(angle) * 16.0f);
    int sz = int(p.z + std::sin(angle) * 16.0f);
    int gh = w.groundHeight(sx, sz);
    if (gh < int(SEA_LEVEL) + 1) { sx = int(p.x); sz = int(p.z); gh = w.groundHeight(sx, sz); }
    return glm::vec3(float(sx) + 0.5f,
                     float(std::max(gh, int(SEA_LEVEL) + 1)) + 1.0f + PLAYER_HEIGHT * 0.5f,
                     float(sz) + 0.5f);
}

// THE single movement implementation used by both client prediction and server.
inline void stepBody(const World& w, PlayerBody& b, const InputState& in, float dt) {
    b.yaw = in.yaw;
    b.pitch = in.pitch;
    b.crouch = (in.buttons & BTN_CROUCH) != 0;

    glm::vec3 forward(std::sin(b.yaw), 0.0f, -std::cos(b.yaw));
    glm::vec3 right(std::cos(b.yaw), 0.0f, std::sin(b.yaw));
    glm::vec3 wish = forward * float(in.moveZ) + right * float(in.moveX);
    if (glm::length(wish) > 0.0f) wish = glm::normalize(wish);

    float speed = b.crouch ? 2.2f : ((in.buttons & BTN_SPRINT) ? 6.5f : 4.5f);
    float accel = b.onGround ? 40.0f : 8.0f;
    float blend = std::min(1.0f, accel * dt);
    b.vel.x += (wish.x * speed - b.vel.x) * blend;
    b.vel.z += (wish.z * speed - b.vel.z) * blend;

    if ((in.buttons & BTN_JUMP) && b.onGround) {
        b.vel.y = 7.2f;
        b.onGround = false;
    }
    b.vel.y -= 22.0f * dt;
    b.vel.y = std::max(b.vel.y, -40.0f);

    w.moveBody(b.pos, b.vel * dt, PLAYER_RADIUS, PLAYER_HEIGHT, b.onGround);
    if (b.onGround && b.vel.y < 0.0f) b.vel.y = 0.0f;
}

} // namespace akill
