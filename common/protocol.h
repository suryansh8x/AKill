#pragma once

#include <cstdint>

namespace akill {

constexpr uint16_t SERVER_PORT   = 25565;
constexpr uint32_t WORLD_SEED    = 1337;
constexpr float    TICK_RATE     = 30.0f;
constexpr float    TICK_DT       = 1.0f / TICK_RATE;
constexpr int      MAX_PLAYERS   = 100;
constexpr int      MAX_INPUTS    = 64;   // prediction history window

// Button bitmask
constexpr uint8_t BTN_JUMP   = 1 << 0;
constexpr uint8_t BTN_SPRINT = 1 << 1;
constexpr uint8_t BTN_CROUCH = 1 << 2;

enum PacketType : uint8_t {
    PKT_CLIENT_INPUT    = 1,  // unreliable, channel 0
    PKT_SERVER_SNAPSHOT = 2,  // unreliable, channel 0
    PKT_WELCOME         = 3,  // reliable,   channel 1
};

// Channel 0, client -> server, 30x per second.
// Kept as a POD struct for Milestone 2; will be bit-packed in a later slice.
struct InputPacket {
    uint8_t  type = PKT_CLIENT_INPUT;
    uint8_t  pad[3] = {};
    uint32_t seq = 0;
    float    yaw = 0.0f;
    float    pitch = 0.0f;
    int8_t   moveX = 0;   // -1 = A, +1 = D
    int8_t   moveZ = 0;   // -1 = S, +1 = W
    uint8_t  buttons = 0;
};

struct InputState {
    float  yaw = 0.0f;
    float  pitch = 0.0f;
    int8_t moveX = 0;
    int8_t moveZ = 0;
    uint8_t buttons = 0;
};

struct PlayerState {
    uint32_t id = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float yaw = 0.0f, pitch = 0.0f;
    uint8_t flags = 0;    // bit0 = crouching
};

struct WelcomePacket {
    uint8_t  type = PKT_WELCOME;
    uint8_t  pad[3] = {};
    uint32_t playerId = 0;
    uint32_t seed = WORLD_SEED;
};

// Channel 0, server -> client, 30x per second.
struct SnapshotPacket {
    uint8_t  type = PKT_SERVER_SNAPSHOT;
    uint8_t  pad[3] = {};
    uint32_t tick = 0;
    uint32_t lastProcessedSeq = 0;
    uint8_t  count = 0;
    PlayerState players[MAX_PLAYERS];
};

} // namespace akill
