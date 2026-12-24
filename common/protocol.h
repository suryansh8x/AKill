#pragma once

#include <cstdint>

namespace akill {

constexpr uint16_t SERVER_PORT   = 25565;
constexpr uint32_t WORLD_SEED    = 1337;
constexpr float    TICK_RATE     = 30.0f;
constexpr float    TICK_DT       = 1.0f / TICK_RATE;
constexpr int      MAX_PLAYERS   = 100;
constexpr int      MAX_INPUTS    = 64;   // prediction history window

constexpr uint8_t  MAX_HEALTH    = 100;
constexpr uint8_t  MAG_SIZE      = 30;
constexpr float    FIRE_INTERVAL = 0.15f;
constexpr float    RELOAD_TIME   = 1.5f;
constexpr uint8_t  WEAPON_DAMAGE = 34;
constexpr float    WEAPON_RANGE  = 120.0f;

// Button bitmask
constexpr uint8_t BTN_JUMP   = 1 << 0;
constexpr uint8_t BTN_SPRINT = 1 << 1;
constexpr uint8_t BTN_CROUCH = 1 << 2;

// PlayerState flags bitmask
constexpr uint8_t FLAG_CROUCH = 1 << 0;
constexpr uint8_t FLAG_DEAD   = 1 << 1;

enum PacketType : uint8_t {
    PKT_CLIENT_INPUT     = 1,  // unreliable, channel 0
    PKT_SERVER_SNAPSHOT  = 2,  // unreliable, channel 0
    PKT_WELCOME          = 3,  // reliable,   channel 1
    PKT_CLIENT_SHOT      = 4,  // unreliable, channel 0
    PKT_CLIENT_RELOAD    = 5,  // reliable,   channel 1
    PKT_SERVER_EVENT     = 6,  // reliable,   channel 1
};

enum EventType : uint8_t {
    EVT_HIT     = 1,
    EVT_KILL    = 2,
    EVT_RESPAWN = 3,
};

// Channel 0, client -> server, 30x per second.
// Kept as POD structs for now; will be bit-packed in a later slice.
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
    float   yaw = 0.0f;
    float   pitch = 0.0f;
    int8_t  moveX = 0;
    int8_t  moveZ = 0;
    uint8_t buttons = 0;
};

struct ShotPacket {
    uint8_t  type = PKT_CLIENT_SHOT;
    uint8_t  pad[3] = {};
    uint32_t shotId = 0;
    uint32_t clientSeq = 0;  // last input seq when fired -> ping estimate
    float    yaw = 0.0f;
    float    pitch = 0.0f;
};

struct ReloadPacket {
    uint8_t type = PKT_CLIENT_RELOAD;
    uint8_t pad[3] = {};
};

struct WelcomePacket {
    uint8_t  type = PKT_WELCOME;
    uint8_t  pad[3] = {};
    uint32_t playerId = 0;
    uint32_t seed = WORLD_SEED;
};

struct GameEventPacket {
    uint8_t  type = PKT_SERVER_EVENT;
    uint8_t  event = 0;      // EventType
    uint8_t  pad[2] = {};
    uint32_t shooterId = 0;
    uint32_t victimId = 0;
    uint8_t  damage = 0;
    uint8_t  victimHealth = 0;
};

struct PlayerState {
    uint32_t id = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float yaw = 0.0f, pitch = 0.0f;
    uint8_t health = MAX_HEALTH;
    uint8_t flags = 0;       // FLAG_*
    uint8_t ammo = MAG_SIZE;
    uint8_t pad = 0;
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
