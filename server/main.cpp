#include "movement.h"
#include "protocol.h"
#include "world.h"

#include <enet/enet.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

using namespace akill;

struct ServerPlayer {
    uint32_t   id = 0;
    ENetPeer*  peer = nullptr;
    PlayerBody body;
    InputState lastInput;
    uint32_t   lastSeq = 0;
};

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

    auto last = std::chrono::steady_clock::now();
    double accum = 0.0;

    for (;;) {
        auto now = std::chrono::steady_clock::now();
        accum += std::chrono::duration<double>(now - last).count();
        last = now;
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
                    if (ev.packet->dataLength >= sizeof(InputPacket)) {
                        InputPacket in;
                        std::memcpy(&in, ev.packet->data, sizeof(in));
                        if (in.type == PKT_CLIENT_INPUT) {
                            uint32_t id = uint32_t(uintptr_t(ev.peer->data));
                            auto it = players.find(id);
                            if (it != players.end() && in.seq > it->second.lastSeq) {
                                InputState st{};
                                st.yaw = in.yaw;
                                st.pitch = std::clamp(in.pitch, -1.54f, 1.54f);
                                st.moveX = std::clamp(in.moveX, int8_t(-1), int8_t(1));
                                st.moveZ = std::clamp(in.moveZ, int8_t(-1), int8_t(1));
                                st.buttons = in.buttons;
                                it->second.lastSeq = in.seq;
                                it->second.lastInput = st;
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
            snap.tick = tick;
            snap.count = 0;

            for (auto& [id, p] : players) {
                stepBody(world, p.body, p.lastInput, TICK_DT);
                if (snap.count < MAX_PLAYERS) {
                    PlayerState st{};
                    st.id = id;
                    st.x = p.body.pos.x;
                    st.y = p.body.pos.y;
                    st.z = p.body.pos.z;
                    st.yaw = p.body.yaw;
                    st.pitch = p.body.pitch;
                    st.flags = p.body.crouch ? 1 : 0;
                    snap.players[snap.count++] = st;
                }
            }

            // Each peer gets its own lastProcessedSeq for client reconciliation.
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
