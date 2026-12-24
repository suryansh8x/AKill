#include "combat.h"
#include "movement.h"
#include "protocol.h"
#include "world.h"

#include <enet/enet.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <unordered_map>

using namespace akill;

struct PosSample {
    uint32_t tick;
    glm::vec3 pos;
};

struct ServerPlayer {
    uint32_t   id = 0;
    ENetPeer*  peer = nullptr;
    PlayerBody body;
    InputState lastInput;
    uint32_t   lastSeq = 0;
    uint32_t   lastShotId = 0;
    uint8_t    health = MAX_HEALTH;
    uint8_t    ammo = MAG_SIZE;
    bool       alive = true;
    double     lastFireTime = -10.0;
    double     reloadUntil = 0.0;
    uint32_t   respawnTick = 0;
    std::deque<PosSample> history;   // ~1.5s of positions for lag compensation
};

glm::vec3 sampleAt(const std::deque<PosSample>& hist, uint32_t targetTick) {
    if (hist.empty()) return glm::vec3(0.0f);
    for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
        if (it->tick <= targetTick) return it->pos;
    }
    return hist.front().pos;
}

int main() {
    if (enet_initialize() != 0) {
        std::fprintf(stderr, "enet_initialize failed\n");
        return 1;
    }
    std::atexit(enet_deinitialize);

    std::printf("Generating world (seed %u)...\n", WORLD_SEED);
    World world;
    world.generate(WORLD_SEED);

    ENetAddress address{ENET_HOST_ANY, SERVER_PORT};
    ENetHost* server = enet_host_create(&address, MAX_PLAYERS, 2, 0, 0);
    if (!server) {
        std::fprintf(stderr, "enet_host_create failed (port %u in use?)\n", SERVER_PORT);
        return 1;
    }
    std::printf("AKill server listening on port %u at %u Hz\n", SERVER_PORT,
                unsigned(TICK_RATE));

    std::unordered_map<uint32_t, ServerPlayer> players;
    uint32_t nextId = 1;
    uint32_t tick = 0;
    SnapshotPacket snap{};
    snap.type = PKT_SERVER_SNAPSHOT;

    auto sendEvent = [](ENetPeer* target, EventType ev, uint32_t shooter,
                        uint32_t victim, uint8_t damage, uint8_t victimHealth) {
        GameEventPacket ep{};
        ep.event = ev;
        ep.shooterId = shooter;
        ep.victimId = victim;
        ep.damage = damage;
        ep.victimHealth = victimHealth;
        ENetPacket* p = enet_packet_create(&ep, sizeof(ep), ENET_PACKET_FLAG_RELIABLE);
        enet_peer_send(target, 1, p);
    };

    auto last = std::chrono::steady_clock::now();
    double accum = 0.0;

    for (;;) {
        auto nowTime = std::chrono::steady_clock::now();
        double now = std::chrono::duration<double>(nowTime.time_since_epoch()).count();
        accum += std::chrono::duration<double>(nowTime - last).count();
        last = nowTime;
        accum = std::min(accum, 0.25);

        ENetEvent ev;
        while (enet_host_service(server, &ev, 0) > 0) {
            switch (ev.type) {
                case ENET_EVENT_TYPE_CONNECT: {
                    uint32_t id = nextId++;
                    ev.peer->data = reinterpret_cast<void*>(uintptr_t(id));
                    ServerPlayer p;
                    p.id = id;
                    p.peer = ev.peer;
                    p.body.pos = spawnPosition(world, id);
                    p.history.push_back({0, p.body.pos});
                    players.emplace(id, p);

                    WelcomePacket welcome{};
                    welcome.playerId = id;
                    welcome.seed = WORLD_SEED;
                    ENetPacket* wp = enet_packet_create(&welcome, sizeof(welcome),
                                                        ENET_PACKET_FLAG_RELIABLE);
                    enet_peer_send(ev.peer, 1, wp);
                    std::printf("player %u connected (%08x:%u)\n", id,
                                ev.peer->address.host, ev.peer->address.port);
                    break;
                }
                case ENET_EVENT_TYPE_RECEIVE: {
                    if (ev.packet->dataLength >= 1) {
                        uint8_t kind = ev.packet->data[0];
                        uint32_t id = uint32_t(uintptr_t(ev.peer->data));
                        auto it = players.find(id);

                        if (kind == PKT_CLIENT_INPUT &&
                            ev.packet->dataLength >= sizeof(InputPacket) &&
                            it != players.end()) {
                            InputPacket in;
                            std::memcpy(&in, ev.packet->data, sizeof(in));
                            if (in.seq > it->second.lastSeq) {
                                InputState st{};
                                st.yaw = in.yaw;
                                st.pitch = std::clamp(in.pitch, -1.54f, 1.54f);
                                st.moveX = std::clamp(in.moveX, int8_t(-1), int8_t(1));
                                st.moveZ = std::clamp(in.moveZ, int8_t(-1), int8_t(1));
                                st.buttons = in.buttons;
                                it->second.lastSeq = in.seq;
                                it->second.lastInput = st;
                            }
                        } else if (kind == PKT_CLIENT_RELOAD &&
                                   ev.packet->dataLength >= sizeof(ReloadPacket) &&
                                   it != players.end()) {
                            ServerPlayer& p = it->second;
                            if (p.alive && p.ammo < MAG_SIZE && p.reloadUntil == 0.0) {
                                p.reloadUntil = now + RELOAD_TIME;
                                std::printf("player %u reloading\n", p.id);
                            }
                        } else if (kind == PKT_CLIENT_SHOT &&
                                   ev.packet->dataLength >= sizeof(ShotPacket) &&
                                   it != players.end()) {
                            ServerPlayer& shooter = it->second;
                            ShotPacket shot;
                            std::memcpy(&shot, ev.packet->data, sizeof(shot));

                            if (!shooter.alive || shooter.reloadUntil != 0.0 ||
                                shot.shotId <= shooter.lastShotId ||
                                now - shooter.lastFireTime < FIRE_INTERVAL) {
                                // Ignore duplicate / too-fast / invalid shots.
                            } else if (shooter.ammo == 0) {
                                shooter.reloadUntil = now + RELOAD_TIME;
                            } else {
                                shooter.lastShotId = shot.shotId;
                                shooter.lastFireTime = now;
                                --shooter.ammo;

                                // Estimate shooter one-way delay from input sequence gap.
                                uint32_t rewindTicks =
                                    (shooter.lastSeq >= shot.clientSeq)
                                        ? std::min(15u, shooter.lastSeq - shot.clientSeq)
                                        : 0u;
                                uint32_t targetTick = (tick >= rewindTicks)
                                                      ? tick - rewindTicks : 0;
                                glm::vec3 origin = sampleAt(shooter.history, targetTick)
                                                   + glm::vec3(0.0f, EYE_OFFSET, 0.0f);
                                glm::vec3 dir = aimDirection(
                                    std::clamp(shot.yaw, -100.0f, 100.0f),
                                    std::clamp(shot.pitch, -1.54f, 1.54f));
                                float worldDist = world.raycast(origin, dir, WEAPON_RANGE);

                                // Rewound ray-vs-player AABB test.
                                uint32_t victimId = 0;
                                float closest = worldDist;
                                for (auto& [oid, target] : players) {
                                    if (oid == shooter.id || !target.alive) continue;
                                    glm::vec3 tp = sampleAt(target.history, targetTick);
                                    AABB box{tp - glm::vec3(PLAYER_RADIUS, PLAYER_HEIGHT * 0.5f, PLAYER_RADIUS),
                                             tp + glm::vec3(PLAYER_RADIUS, PLAYER_HEIGHT * 0.5f, PLAYER_RADIUS)};
                                    float t = rayAABB(origin, dir, box, closest);
                                    if (t > 0.0f && t < closest) {
                                        closest = t;
                                        victimId = oid;
                                    }
                                }

                                if (victimId != 0) {
                                    ServerPlayer& victim = players[victimId];
                                    uint8_t dmg = std::min<uint8_t>(victim.health, WEAPON_DAMAGE);
                                    victim.health = uint8_t(victim.health - dmg);
                                    sendEvent(shooter.peer, EVT_HIT, shooter.id,
                                              victimId, dmg, victim.health);
                                    sendEvent(victim.peer, EVT_HIT, shooter.id,
                                              victimId, dmg, victim.health);
                                    std::printf("player %u hit player %u for %u (hp %u, rewind %u ticks)\n",
                                                shooter.id, victimId, dmg, victim.health, rewindTicks);
                                    if (victim.health == 0) {
                                        victim.alive = false;
                                        victim.respawnTick = tick + uint32_t(3.0f * TICK_RATE);
                                        for (auto& [pid, other] : players)
                                            sendEvent(other.peer, EVT_KILL, shooter.id,
                                                      victimId, dmg, 0);
                                        std::printf("KILL: player %u killed player %u\n",
                                                    shooter.id, victimId);
                                    }
                                }
                            }
                        }
                    }
                    enet_packet_destroy(ev.packet);
                    break;
                }
                case ENET_EVENT_TYPE_DISCONNECT: {
                    uint32_t id = uint32_t(uintptr_t(ev.peer->data));
                    players.erase(id);
                    std::printf("player %u disconnected\n", id);
                    break;
                }
                default: break;
            }
        }

        while (accum >= TICK_DT) {
            ++tick;

            for (auto& [id, p] : players) {
                if (p.reloadUntil != 0.0 && now >= p.reloadUntil) {
                    p.ammo = MAG_SIZE;
                    p.reloadUntil = 0.0;
                }
                if (!p.alive && tick >= p.respawnTick) {
                    p.alive = true;
                    p.health = MAX_HEALTH;
                    p.ammo = MAG_SIZE;
                    p.body.pos = spawnPosition(world, p.id);
                    p.body.vel = glm::vec3(0.0f);
                    p.history.clear();
                    sendEvent(p.peer, EVT_RESPAWN, p.id, p.id, 0, MAX_HEALTH);
                    std::printf("player %u respawned\n", p.id);
                }
                if (p.alive)
                    stepBody(world, p.body, p.lastInput, TICK_DT);

                p.history.push_back({tick, p.body.pos});
                while (p.history.size() > 48) p.history.pop_front(); // 1.6s @ 30Hz
            }

            snap.tick = tick;
            snap.count = 0;
            for (auto& [id, p] : players) {
                if (snap.count >= MAX_PLAYERS) break;
                PlayerState st{};
                st.id = id;
                st.x = p.body.pos.x;
                st.y = p.body.pos.y;
                st.z = p.body.pos.z;
                st.yaw = p.body.yaw;
                st.pitch = p.body.pitch;
                st.health = p.health;
                st.flags = uint8_t((p.body.crouch ? FLAG_CROUCH : 0) |
                                   (p.alive ? 0 : FLAG_DEAD));
                st.ammo = p.ammo;
                snap.players[snap.count++] = st;
            }

            for (auto& [id, p] : players) {
                SnapshotPacket out = snap;
                out.lastProcessedSeq = p.lastSeq;
                ENetPacket* packet = enet_packet_create(&out, sizeof(out), 0);
                enet_peer_send(p.peer, 0, packet);
            }
            accum -= TICK_DT;
        }

        auto sleepFor = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(TICK_DT - accum));
        std::this_thread::sleep_for(std::max(sleepFor, std::chrono::nanoseconds(0)));
    }

    enet_host_destroy(server);
    return 0;
}
