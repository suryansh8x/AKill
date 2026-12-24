#include "combat.h"
#include "movement.h"
#include "protocol.h"
#include "world.h"
#include "tools/latency.h"

#include <SDL2/SDL.h>
#include <GL/glew.h>
#include <enet/enet.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace akill;

namespace {

constexpr int   WINDOW_W      = 1280;
constexpr int   WINDOW_H      = 720;
constexpr int   RENDER_CHUNKS = 12;   // 12 chunks = 192m draw radius
constexpr float FOG_START     = 90.0f;
constexpr float FOG_END       = 185.0f;

const glm::vec3 FOG_COLOR(0.55f, 0.72f, 0.90f);

double nowSeconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader error: %s\n", log);
        std::abort();
    }
    return s;
}

GLuint linkProgram(const char* vs, const char* fs) {
    GLuint p = glCreateProgram();
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Link error: %s\n", log);
        std::abort();
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

// 6 floats per vertex: position + baked flat color
struct Vertex { float x, y, z, r, g, b; };
struct UIVertex { float x, y, r, g, b, a; };
struct ChunkMesh { GLuint vao = 0, vbo = 0; GLsizei count = 0; bool dirty = true; };
struct PendingInput { uint32_t seq; InputState input; };
struct RemotePlayer { PlayerState prev, curr; double currArrival = 0.0; bool seen = false; };
struct KillFeedEntry { uint32_t killer, victim; double time; };

static const int FACE_N[6][3] = {
    { 1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0,-1, 0}, {0, 0, 1}, {0, 0,-1}
};
static const int FACE_U[6][3] = {
    {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}
};
static const int FACE_V[6][3] = {
    {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}
};
static const int FACE_CORNERS[6][4][3] = {
    {{1,0,0},{1,1,0},{1,1,1},{1,0,1}}, // +X
    {{0,0,1},{0,1,1},{0,1,0},{0,0,0}}, // -X
    {{0,1,1},{1,1,1},{1,1,0},{0,1,0}}, // +Y
    {{0,0,0},{1,0,0},{1,0,1},{0,0,1}}, // -Y
    {{1,0,1},{1,1,1},{0,1,1},{0,0,1}}, // +Z
    {{0,0,0},{0,1,0},{1,1,0},{1,0,0}}, // -Z
};
static constexpr float FACE_SHADE[6] = {0.78f, 0.72f, 1.00f, 0.45f, 0.88f, 0.68f};
static const glm::vec3 PALETTE[8] = {
    {0.90f, 0.25f, 0.25f}, {0.25f, 0.55f, 0.95f},
    {0.30f, 0.80f, 0.35f}, {0.95f, 0.60f, 0.20f},
    {0.70f, 0.35f, 0.90f}, {0.20f, 0.85f, 0.85f},
    {0.95f, 0.85f, 0.25f}, {0.95f, 0.45f, 0.70f},
};

float vertexAO(const World& w, int face, int x, int y, int z, const int c[3]) {
    int su = (c[0]*FACE_U[face][0] + c[1]*FACE_U[face][1] + c[2]*FACE_U[face][2]) ? 1 : -1;
    int sv = (c[0]*FACE_V[face][0] + c[1]*FACE_V[face][1] + c[2]*FACE_V[face][2]) ? 1 : -1;
    int ox = x + FACE_N[face][0], oy = y + FACE_N[face][1], oz = z + FACE_N[face][2];
    int occ = 0;
    if (w.solid(ox + FACE_U[face][0]*su, oy + FACE_U[face][1]*su, oz + FACE_U[face][2]*su)) ++occ;
    if (w.solid(ox + FACE_V[face][0]*sv, oy + FACE_V[face][1]*sv, oz + FACE_V[face][2]*sv)) ++occ;
    if (w.solid(ox + FACE_U[face][0]*su + FACE_V[face][0]*sv,
                oy + FACE_U[face][1]*su + FACE_V[face][1]*sv,
                oz + FACE_U[face][2]*su + FACE_V[face][2]*sv)) ++occ;
    return 1.0f - 0.13f * float(occ);
}

void buildChunk(const World& w, int cx, int cz, ChunkMesh& mesh) {
    std::vector<Vertex> verts;
    int x0 = cx * CHUNK_SIZE, z0 = cz * CHUNK_SIZE;
    for (int y = 0; y < WORLD_HEIGHT; ++y)
        for (int z = z0; z < z0 + CHUNK_SIZE; ++z)
            for (int x = x0; x < x0 + CHUNK_SIZE; ++x) {
                Block b = w.get(x, y, z);
                if (b == AIR) continue;
                for (int f = 0; f < 6; ++f) {
                    if (w.solid(x + FACE_N[f][0], y + FACE_N[f][1], z + FACE_N[f][2]))
                        continue;
                    glm::vec3 col = World::blockColor(b, f);
                    auto push = [&](int ci) {
                        const int* c = FACE_CORNERS[f][ci];
                        float ao = vertexAO(w, f, x, y, z, c);
                        verts.push_back({float(x + c[0]), float(y + c[1]), float(z + c[2]),
                                         col.r * ao, col.g * ao, col.b * ao});
                    };
                    push(0); push(1); push(2);
                    push(0); push(2); push(3);
                }
            }

    if (!mesh.vao) {
        glGenVertexArrays(1, &mesh.vao);
        glGenBuffers(1, &mesh.vbo);
        glBindVertexArray(mesh.vao);
        glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
        glBindVertexArray(0);
    }
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(Vertex)),
                 verts.data(), GL_STATIC_DRAW);
    mesh.count = GLsizei(verts.size());
    mesh.dirty = false;
}

void addBox(std::vector<Vertex>& verts, const glm::vec3& center,
            const glm::vec3& half, const glm::vec3& col, float yaw) {
    float c = std::cos(-yaw), s = std::sin(-yaw);
    auto rotY = [&](const glm::vec3& p) {
        return glm::vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    };
    for (int f = 0; f < 6; ++f) {
        glm::vec3 n(FACE_N[f][0], FACE_N[f][1], FACE_N[f][2]);
        glm::vec3 u(FACE_U[f][0], FACE_U[f][1], FACE_U[f][2]);
        glm::vec3 v(FACE_V[f][0], FACE_V[f][1], FACE_V[f][2]);
        glm::vec3 shade = col * FACE_SHADE[f];
        auto push = [&](int ci) {
            const int* k = FACE_CORNERS[f][ci];
            int su = (k[0]*u.x + k[1]*u.y + k[2]*u.z) ? 1 : -1;
            int sv = (k[0]*v.x + k[1]*v.y + k[2]*v.z) ? 1 : -1;
            glm::vec3 p = center + rotY(half * (n + u * float(su) + v * float(sv)));
            verts.push_back({p.x, p.y, p.z, shade.r, shade.g, shade.b});
        };
        push(0); push(1); push(2);
        push(0); push(2); push(3);
    }
}

void addPlayerModel(std::vector<Vertex>& verts, const glm::vec3& pos, float yaw, uint32_t id) {
    glm::vec3 col = PALETTE[id % 8];
    addBox(verts, pos + glm::vec3(0.0f, -0.20f, 0.0f),
           glm::vec3(0.32f, 0.60f, 0.22f), col, yaw);
    addBox(verts, pos + glm::vec3(0.0f, 0.55f, 0.0f),
           glm::vec3(0.26f, 0.30f, 0.26f), glm::vec3(0.90f, 0.78f, 0.62f), yaw);
}

void drawRect(std::vector<UIVertex>& v, int w, int h,
              float x, float y, float rw, float rh, const glm::vec4& col) {
    float x0 = x / (w * 0.5f) - 1.0f, x1 = (x + rw) / (w * 0.5f) - 1.0f;
    float y0 = y / (h * 0.5f) - 1.0f, y1 = (y + rh) / (h * 0.5f) - 1.0f;
    auto p = [&](float px, float py) { v.push_back({px, py, col.r, col.g, col.b, col.a}); };
    p(x0,y0); p(x1,y0); p(x1,y1);
    p(x0,y0); p(x1,y1); p(x0,y1);
}

struct Plane { glm::vec4 p; };
std::array<Plane, 6> frustumPlanes(const glm::mat4& m) {
    auto row = [&](int i) { return glm::vec4(m[0][i], m[1][i], m[2][i], m[3][i]); };
    return {Plane{row(3)+row(0)}, Plane{row(3)-row(0)},
            Plane{row(3)+row(1)}, Plane{row(3)-row(1)},
            Plane{row(3)+row(2)}, Plane{row(3)-row(2)}};
}
bool boxVisible(const std::array<Plane, 6>& planes, const glm::vec3& mn, const glm::vec3& mx) {
    for (const auto& pl : planes) {
        glm::vec3 v{pl.p.x > 0 ? mx.x : mn.x,
                    pl.p.y > 0 ? mx.y : mn.y,
                    pl.p.z > 0 ? mx.z : mn.z};
        if (pl.p.x*v.x + pl.p.y*v.y + pl.p.z*v.z + pl.p.w < 0) return false;
    }
    return true;
}

InputState readInput(float yaw, float pitch, const Uint8* keys) {
    InputState in{};
    in.yaw = yaw;
    in.pitch = pitch;
    in.moveZ = int8_t((keys[SDL_SCANCODE_W] ? 1 : 0) - (keys[SDL_SCANCODE_S] ? 1 : 0));
    in.moveX = int8_t((keys[SDL_SCANCODE_D] ? 1 : 0) - (keys[SDL_SCANCODE_A] ? 1 : 0));
    in.buttons = uint8_t((keys[SDL_SCANCODE_SPACE] ? BTN_JUMP : 0) |
                         (keys[SDL_SCANCODE_LSHIFT] ? BTN_SPRINT : 0) |
                         ((keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_C]) ? BTN_CROUCH : 0));
    return in;
}

} // namespace

int main(int argc, char** argv) {
    double latencyMs = 0.0, jitterMs = 0.0, lossRate = 0.0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--latency" && i + 1 < argc) latencyMs = std::atof(argv[++i]);
        else if (arg == "--jitter" && i + 1 < argc) jitterMs = std::atof(argv[++i]);
        else if (arg == "--loss" && i + 1 < argc) lossRate = std::atof(argv[++i]);
    }
    LatencySim sim;
    sim.configure(latencyMs, jitterMs, lossRate);

    // ---- Window + OpenGL ----
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS) != 0) {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("AKill - Milestone 3",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, WINDOW_W, WINDOW_H,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) { std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError()); return 1; }
    SDL_GLContext gl = SDL_GL_CreateContext(win);
    if (!gl) { std::fprintf(stderr, "SDL_GL_CreateContext: %s\n", SDL_GetError()); return 1; }
    SDL_GL_SetSwapInterval(1);

    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { std::fprintf(stderr, "glewInit failed\n"); return 1; }
    glGetError();
    std::printf("OpenGL %s\n", glGetString(GL_VERSION));

    const char* vsSrc = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uVP;
uniform vec3 uCamPos;
out vec3 vColor;
out float vDist;
void main() {
    gl_Position = uVP * vec4(aPos, 1.0);
    vColor = aColor;
    vDist = length(aPos - uCamPos);
})";
    const char* fsSrc = R"(
#version 330 core
in vec3 vColor;
in float vDist;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
out vec4 outColor;
void main() {
    float f = clamp((vDist - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    outColor = vec4(mix(vColor, uFogColor, f * f), 1.0);
})";
    GLuint worldProg = linkProgram(vsSrc, fsSrc);
    GLint uVP = glGetUniformLocation(worldProg, "uVP");
    GLint uCamPos = glGetUniformLocation(worldProg, "uCamPos");
    GLint uFogColor = glGetUniformLocation(worldProg, "uFogColor");
    GLint uFogStart = glGetUniformLocation(worldProg, "uFogStart");
    GLint uFogEnd = glGetUniformLocation(worldProg, "uFogEnd");

    GLuint uiProg = linkProgram(R"(
#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec4 aColor;
out vec4 vColor;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vColor = aColor; })", R"(
#version 330 core
in vec4 vColor;
out vec4 outColor;
void main() { outColor = vColor; })");

    GLuint playerVAO = 0, playerVBO = 0;
    glGenVertexArrays(1, &playerVAO);
    glGenBuffers(1, &playerVBO);
    glBindVertexArray(playerVAO);
    glBindBuffer(GL_ARRAY_BUFFER, playerVBO);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glBindVertexArray(0);

    GLuint uiVAO = 0, uiVBO = 0;
    glGenVertexArrays(1, &uiVAO);
    glGenBuffers(1, &uiVBO);
    glBindVertexArray(uiVAO);
    glBindBuffer(GL_ARRAY_BUFFER, uiVBO);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(2 * sizeof(float)));
    glBindVertexArray(0);

    // ---- World ----
    std::printf("Generating world (seed %u)...\n", WORLD_SEED);
    World world;
    world.generate(WORLD_SEED);

    // ---- Networking ----
    if (enet_initialize() != 0) {
        std::fprintf(stderr, "enet_initialize failed\n");
        return 1;
    }
    std::atexit(enet_deinitialize);

    ENetAddress addr;
    enet_address_set_host(&addr, "127.0.0.1");
    addr.port = SERVER_PORT;
    ENetHost* client = enet_host_create(nullptr, 1, 2, 0, 0);
    if (!client) { std::fprintf(stderr, "enet_host_create failed\n"); return 1; }
    ENetPeer* peer = enet_host_connect(client, &addr, 2, 0);
    if (!peer) { std::fprintf(stderr, "No available peers for connect\n"); return 1; }
    std::printf("Connecting to 127.0.0.1:%u...\n", SERVER_PORT);
    if (sim.enabled())
        std::printf("Latency simulator: %.0fms +/- %.0fms, %.0f%% loss\n",
                    latencyMs, jitterMs, lossRate * 100.0);

    // ---- Local gameplay state ----
    uint32_t myId = 0;
    PlayerBody local;
    local.pos = spawnPosition(world, 1);
    glm::vec3 prevLocalPos = local.pos;
    float yaw = 0.0f, pitch = 0.0f;
    uint32_t inputSeq = 0;
    uint32_t shotId = 0;
    double nextFireAt = 0.0;
    double reloadingUntil = 0.0;
    double hitmarkerUntil = 0.0;
    double damageFlashUntil = 0.0;
    uint8_t myHealth = MAX_HEALTH;
    uint8_t myAmmo = MAG_SIZE;
    bool myAlive = true;
    std::deque<PendingInput> pending;
    std::unordered_map<uint32_t, RemotePlayer> remotes;
    std::deque<KillFeedEntry> killFeed;
    bool connected = false;

    std::unordered_map<uint64_t, ChunkMesh> chunks;
    auto chunkKey = [](int cx, int cz) -> uint64_t {
        return (uint64_t(cz) << 32) | uint32_t(cx);
    };

    glEnable(GL_DEPTH_TEST);
    glClearColor(FOG_COLOR.r, FOG_COLOR.g, FOG_COLOR.b, 1.0f);

    bool running = true;
    double lastTime = nowSeconds();
    double accum = 0.0;
    double fpsTimer = 0.0;
    int fpsFrames = 0;

    while (running) {
        double now = nowSeconds();
        double dt = std::min(now - lastTime, 0.1);
        lastTime = now;

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = false;
            else if (ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_ESCAPE) {
                SDL_SetRelativeMouseMode(SDL_FALSE);
            } else if (ev.type == SDL_MOUSEBUTTONDOWN && ev.button.button == SDL_BUTTON_LEFT) {
                SDL_SetRelativeMouseMode(SDL_TRUE);
            } else if (ev.type == SDL_MOUSEMOTION &&
                       SDL_GetRelativeMouseMode() == SDL_TRUE) {
                yaw   += ev.motion.xrel * 0.0022f;
                pitch -= ev.motion.yrel * 0.0022f;
                pitch = std::clamp(pitch, -1.54f, 1.54f);
            } else if (ev.type == SDL_WINDOWEVENT &&
                       ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                glViewport(0, 0, ev.window.data1, ev.window.data2);
            }
        }

        // ---- Network events (routed through latency simulator) ----
        ENetEvent nev;
        while (enet_host_service(client, &nev, 0) > 0) {
            if (nev.type == ENET_EVENT_TYPE_CONNECT) {
                connected = true;
                std::printf("Connected to server\n");
            } else if (nev.type == ENET_EVENT_TYPE_DISCONNECT) {
                connected = false;
                myId = 0;
                remotes.clear();
                pending.clear();
                std::printf("Disconnected from server\n");
            } else if (nev.type == ENET_EVENT_TYPE_RECEIVE) {
                sim.holdIncoming(nev.packet->data, nev.packet->dataLength, now);
                enet_packet_destroy(nev.packet);
            }
        }

        sim.update(now, [&](const std::vector<uint8_t>& data) {
            if (data.empty()) return;
            uint8_t kind = data[0];
            if (kind == PKT_WELCOME && data.size() >= sizeof(WelcomePacket)) {
                WelcomePacket w;
                std::memcpy(&w, data.data(), sizeof(w));
                myId = w.playerId;
                local = PlayerBody{};
                local.pos = spawnPosition(world, myId);
                prevLocalPos = local.pos;
                myHealth = MAX_HEALTH;
                myAmmo = MAG_SIZE;
                myAlive = true;
                reloadingUntil = 0.0;
                pending.clear();
                inputSeq = 0;
                std::printf("Assigned player ID %u (world seed %u)\n", myId, w.seed);
            } else if (kind == PKT_SERVER_SNAPSHOT &&
                       data.size() >= sizeof(SnapshotPacket)) {
                SnapshotPacket snap;
                std::memcpy(&snap, data.data(), sizeof(snap));

                std::unordered_set<uint32_t> aliveIds;
                for (int i = 0; i < snap.count; ++i) {
                    const PlayerState& st = snap.players[i];
                    aliveIds.insert(st.id);
                    if (st.id == myId) {
                        myHealth = st.health;
                        myAmmo = st.ammo;
                        myAlive = (st.flags & FLAG_DEAD) == 0;
                        glm::vec3 serverPos(st.x, st.y, st.z);
                        glm::vec3 correction = serverPos - local.pos;
                        if (glm::length(correction) > 2.0f)
                            local.vel = glm::vec3(0.0f);
                        local.pos = serverPos;
                        prevLocalPos += correction;
                        for (const auto& p : pending)
                            if (p.seq > snap.lastProcessedSeq)
                                stepBody(world, local, p.input, TICK_DT);
                        while (!pending.empty() &&
                               pending.front().seq <= snap.lastProcessedSeq)
                            pending.pop_front();
                    } else {
                        auto& r = remotes[st.id];
                        if (!r.seen) {
                            r.prev = st;
                            r.curr = st;
                            r.seen = true;
                        } else {
                            r.prev = r.curr;
                            r.curr = st;
                        }
                        r.currArrival = now;
                    }
                }
                for (auto it = remotes.begin(); it != remotes.end(); ) {
                    if (!aliveIds.count(it->first)) it = remotes.erase(it);
                    else ++it;
                }
            } else if (kind == PKT_SERVER_EVENT &&
                       data.size() >= sizeof(GameEventPacket)) {
                GameEventPacket ep;
                std::memcpy(&ep, data.data(), sizeof(ep));
                if (ep.event == EVT_HIT) {
                    if (ep.shooterId == myId) hitmarkerUntil = now + 0.18;
                    if (ep.victimId == myId) damageFlashUntil = now + 0.25;
                    std::printf("HIT: #%u -> #%u  dmg %u  hp %u\n",
                                ep.shooterId, ep.victimId, ep.damage, ep.victimHealth);
                } else if (ep.event == EVT_KILL) {
                    killFeed.push_back({ep.shooterId, ep.victimId, now});
                    while (killFeed.size() > 5) killFeed.pop_front();
                    std::printf("KILL: #%u killed #%u\n", ep.shooterId, ep.victimId);
                } else if (ep.event == EVT_RESPAWN && ep.victimId == myId) {
                    std::printf("You respawned\n");
                }
            }
        });

        // ---- Reload + firing ----
        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        if (connected && myId != 0 && myAlive) {
            bool wantReload = keys[SDL_SCANCODE_R] || myAmmo == 0;
            if (wantReload && reloadingUntil == 0.0 && myAmmo < MAG_SIZE) {
                reloadingUntil = now + RELOAD_TIME;
                ReloadPacket rp{};
                sim.send(peer, 1, &rp, sizeof(rp), true, now);
            }
            Uint32 mouse = SDL_GetMouseState(nullptr, nullptr);
            bool firing = (mouse & SDL_BUTTON_LMASK) &&
                          SDL_GetRelativeMouseMode() == SDL_TRUE;
            if (firing && reloadingUntil == 0.0 && myAmmo > 0 && now >= nextFireAt) {
                nextFireAt = now + FIRE_INTERVAL;
                ShotPacket sp{};
                sp.shotId = ++shotId;
                sp.clientSeq = inputSeq;
                sp.yaw = yaw;
                sp.pitch = pitch;
                sim.send(peer, 0, &sp, sizeof(sp), false, now);
                --myAmmo;
            }
        }

        // ---- Fixed-step prediction + input sending (30 Hz) ----
        accum += dt;
        while (accum >= TICK_DT) {
            InputState in = readInput(yaw, pitch, keys);
            prevLocalPos = local.pos;
            if (connected && myId != 0) {
                ++inputSeq;
                pending.push_back({inputSeq, in});
                if (pending.size() > MAX_INPUTS) pending.pop_front();

                InputPacket pk{};
                pk.seq = inputSeq;
                pk.yaw = in.yaw;
                pk.pitch = in.pitch;
                pk.moveX = in.moveX;
                pk.moveZ = in.moveZ;
                pk.buttons = in.buttons;
                sim.send(peer, 0, &pk, sizeof(pk), false, now);
            }
            stepBody(world, local, in, TICK_DT);
            accum -= TICK_DT;
        }

        // ---- Camera ----
        int winW = 0, winH = 0;
        SDL_GetWindowSize(win, &winW, &winH);
        float alpha = float(std::clamp(accum / TICK_DT, 0.0, 1.0));
        float eyeOffset = (keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_C])
                          ? CROUCH_EYE : EYE_OFFSET;
        glm::vec3 eye = glm::mix(prevLocalPos, local.pos, alpha)
                        + glm::vec3(0.0f, eyeOffset, 0.0f);
        glm::mat4 view = glm::lookAt(eye, eye + aimDirection(yaw, pitch), glm::vec3(0, 1, 0));
        glm::mat4 proj = glm::perspective(glm::radians(75.0f),
                                         float(winW) / float(winH), 0.05f, 240.0f);
        glm::mat4 vp = proj * view;
        auto planes = frustumPlanes(vp);

        // ---- Render world ----
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(worldProg);
        glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vp));
        glUniform3fv(uCamPos, 1, glm::value_ptr(eye));
        glUniform3fv(uFogColor, 1, glm::value_ptr(FOG_COLOR));
        glUniform1f(uFogStart, FOG_START);
        glUniform1f(uFogEnd, FOG_END);

        int pcx = int(std::floor(local.pos.x / CHUNK_SIZE));
        int pcz = int(std::floor(local.pos.z / CHUNK_SIZE));
        for (int dz = -RENDER_CHUNKS; dz <= RENDER_CHUNKS; ++dz) {
            for (int dx = -RENDER_CHUNKS; dx <= RENDER_CHUNKS; ++dx) {
                int cx = pcx + dx, cz = pcz + dz;
                if (cx < 0 || cx >= WORLD_CHUNKS || cz < 0 || cz >= WORLD_CHUNKS) continue;
                glm::vec3 mn(float(cx * CHUNK_SIZE), 0.0f, float(cz * CHUNK_SIZE));
                glm::vec3 mx = mn + glm::vec3(float(CHUNK_SIZE), float(WORLD_HEIGHT), float(CHUNK_SIZE));
                if (!boxVisible(planes, mn, mx)) continue;
                ChunkMesh& m = chunks[chunkKey(cx, cz)];
                if (m.dirty) buildChunk(world, cx, cz, m);
                if (m.count) {
                    glBindVertexArray(m.vao);
                    glDrawArrays(GL_TRIANGLES, 0, m.count);
                }
            }
        }

        // ---- Render remote players (interpolated) ----
        std::vector<Vertex> playerVerts;
        for (const auto& [id, r] : remotes) {
            float t = float(std::clamp((now - r.currArrival) / TICK_DT, 0.0, 1.0));
            glm::vec3 p = glm::mix(glm::vec3(r.prev.x, r.prev.y, r.prev.z),
                                   glm::vec3(r.curr.x, r.curr.y, r.curr.z), t);
            float dyaw = std::atan2(std::sin(r.curr.yaw - r.prev.yaw),
                                    std::cos(r.curr.yaw - r.prev.yaw));
            addPlayerModel(playerVerts, p, r.prev.yaw + dyaw * t, id);
        }
        if (!playerVerts.empty()) {
            glBindBuffer(GL_ARRAY_BUFFER, playerVBO);
            glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(playerVerts.size() * sizeof(Vertex)),
                         playerVerts.data(), GL_DYNAMIC_DRAW);
            glBindVertexArray(playerVAO);
            glDrawArrays(GL_TRIANGLES, 0, GLsizei(playerVerts.size()));
        }

        // ---- HUD ----
        std::vector<UIVertex> ui;
        float cx = winW * 0.5f, cy = winH * 0.5f;

        // Crosshair
        drawRect(ui, winW, winH, cx - 9, cy - 1, 5, 2, {1,1,1,0.9f});
        drawRect(ui, winW, winH, cx + 4, cy - 1, 5, 2, {1,1,1,0.9f});
        drawRect(ui, winW, winH, cx - 1, cy - 9, 2, 5, {1,1,1,0.9f});
        drawRect(ui, winW, winH, cx - 1, cy + 4, 2, 5, {1,1,1,0.9f});

        // Hitmarker
        if (now < hitmarkerUntil) {
            glm::vec4 hc(1.0f, 0.25f, 0.25f, 1.0f);
            drawRect(ui, winW, winH, cx - 14, cy - 14, 4, 4, hc);
            drawRect(ui, winW, winH, cx + 10, cy - 14, 4, 4, hc);
            drawRect(ui, winW, winH, cx - 14, cy + 10, 4, 4, hc);
            drawRect(ui, winW, winH, cx + 10, cy + 10, 4, 4, hc);
        }

        // Damage flash
        if (now < damageFlashUntil)
            drawRect(ui, winW, winH, 0, 0, float(winW), float(winH), {0.8f,0,0,0.22f});

        // Health bar (bottom-left)
        drawRect(ui, winW, winH, 24, 24, 224, 20, {0,0,0,0.5f});
        float hpFrac = float(myHealth) / float(MAX_HEALTH);
        glm::vec4 hpCol(hpFrac < 0.35f ? 0.95f : 0.25f,
                        hpFrac < 0.35f ? 0.20f : 0.85f, 0.25f, 1.0f);
        drawRect(ui, winW, winH, 26, 26, 220 * hpFrac, 16, hpCol);

        // Ammo pips (bottom-right)
        for (int i = 0; i < MAG_SIZE; ++i) {
            float x = winW - 24.0f - (MAG_SIZE - i) * 7.0f;
            glm::vec4 ac = (i < myAmmo) ? glm::vec4(0.95f, 0.85f, 0.35f, 1.0f)
                                        : glm::vec4(0.2f, 0.2f, 0.2f, 0.5f);
            drawRect(ui, winW, winH, x, 24, 5, 22, ac);
        }
        if (reloadingUntil > now) {
            float frac = 1.0f - float((reloadingUntil - now) / RELOAD_TIME);
            drawRect(ui, winW, winH, winW - 234.0f, 52, 210, 6, {0,0,0,0.5f});
            drawRect(ui, winW, winH, winW - 234.0f, 52, 210 * frac, 6, {0.4f,0.8f,1.0f,1.0f});
        }

        // Kill feed (top-right stripes)
        for (size_t i = 0; i < killFeed.size(); ++i) {
            const auto& kf = killFeed[killFeed.size() - 1 - i];
            float y = winH - 32.0f - float(i) * 24.0f;
            drawRect(ui, winW, winH, winW - 224.0f, y, 200, 18, {0,0,0,0.45f});
            glm::vec3 kc = PALETTE[kf.killer % 8];
            glm::vec3 vc = PALETTE[kf.victim % 8];
            drawRect(ui, winW, winH, winW - 220.0f, y + 4, 50, 10, {kc.r,kc.g,kc.b,1});
            drawRect(ui, winW, winH, winW - 160.0f, y + 7, 20, 4, {1,1,1,0.8f});
            drawRect(ui, winW, winH, winW - 130.0f, y + 4, 50, 10, {vc.r,vc.g,vc.b,1});
        }

        // Death overlay
        if (!myAlive) {
            drawRect(ui, winW, winH, 0, 0, float(winW), float(winH), {0.6f,0,0,0.25f});
            drawRect(ui, winW, winH, cx - 90, cy - 8, 180, 16, {0.9f,0.9f,0.9f,0.8f});
        }

        glUseProgram(uiProg);
        glBindBuffer(GL_ARRAY_BUFFER, uiVBO);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(ui.size() * sizeof(UIVertex)),
                     ui.data(), GL_DYNAMIC_DRAW);
        glBindVertexArray(uiVAO);
        glDrawArrays(GL_TRIANGLES, 0, GLsizei(ui.size()));
        glBindVertexArray(0);

        SDL_GL_SwapWindow(win);

        fpsTimer += dt;
        ++fpsFrames;
        if (fpsTimer >= 1.0) {
            std::printf("FPS: %d  ID: %u  HP: %u  Ammo: %u  players: %zu  pending: %zu\n",
                        fpsFrames, myId, myHealth, myAmmo,
                        remotes.size() + (myId ? 1 : 0), pending.size());
            fpsTimer = 0.0;
            fpsFrames = 0;
        }
    }

    enet_peer_disconnect_now(peer, 0);
    enet_host_destroy(client);
    SDL_GL_DeleteContext(gl);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
