#include "combat.h"
#include "movement.h"
#include "protocol.h"
#include "textures.h"
#include "ui.h"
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
#include <cctype>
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
constexpr int   RENDER_CHUNKS = 12;
constexpr float FOG_START     = 95.0f;
constexpr float FOG_END       = 190.0f;
constexpr float SENSITIVITY   = 0.0022f;

const glm::vec3 FOG_COLOR(0.62f, 0.76f, 0.90f);
const glm::vec3 SUN_DIR(0.45f, 0.75f, 0.35f);
const glm::vec4 PANEL(0.02f, 0.03f, 0.05f, 0.72f);
const glm::vec4 ACCENT(1.00f, 0.55f, 0.15f, 1.00f);
const glm::vec4 WHITE(0.95f, 0.96f, 0.98f, 1.00f);
const glm::vec4 MUTED(0.60f, 0.66f, 0.72f, 1.00f);

enum class Screen { MENU, PLAYING, PAUSED };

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

// 13 floats: pos(3), normal(3), uv(2), layer(1), color(3), shade(1)
// layer >= 0 -> sample Minecraft block texture; layer < 0 -> flat color.
struct Vertex {
    float x, y, z, nx, ny, nz, u, v, layer, r, g, b, shade;
};

int texFor(Block b, int face) {
    switch (b) {
        case GRASS:    return face == 2 ? TEX_GRASS_TOP : (face == 3 ? TEX_DIRT : TEX_GRASS_SIDE);
        case DIRT:     return TEX_DIRT;
        case STONE:    return face == 2 ? TEX_STONE : TEX_COBBLE;
        case CONCRETE: return TEX_BRICKS;
        case WOOD:     return (face == 2 || face == 3) ? TEX_LOG : TEX_PLANKS;
        default:       return TEX_STONE;
    }
}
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

void bindVertexLayout(GLuint vao, GLuint vbo, const std::vector<Vertex>& verts,
                      GLenum usage = GL_STATIC_DRAW) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(Vertex)),
                 verts.data(), usage);
    constexpr GLsizei S = sizeof(Vertex);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, S, (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, S, (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, S, (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, S, (void*)(8 * sizeof(float)));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, S, (void*)(9 * sizeof(float)));
    glEnableVertexAttribArray(5);
    glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, S, (void*)(12 * sizeof(float)));
    glBindVertexArray(0);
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
                    int layer = texFor(b, f);
                    auto push = [&](int ci) {
                        const int* c = FACE_CORNERS[f][ci];
                        float ao = vertexAO(w, f, x, y, z, c);
                        float su = float(c[0]*FACE_U[f][0] + c[1]*FACE_U[f][1] + c[2]*FACE_U[f][2]);
                        float sv = float(c[0]*FACE_V[f][0] + c[1]*FACE_V[f][1] + c[2]*FACE_V[f][2]);
                        verts.push_back({float(x + c[0]), float(y + c[1]), float(z + c[2]),
                                         float(FACE_N[f][0]), float(FACE_N[f][1]), float(FACE_N[f][2]),
                                         su, 1.0f - sv, float(layer),
                                         1.0f, 1.0f, 1.0f, FACE_SHADE[f] * ao});
                    };
                    push(0); push(1); push(2);
                    push(0); push(2); push(3);
                }
            }

    if (!mesh.vao) {
        glGenVertexArrays(1, &mesh.vao);
        glGenBuffers(1, &mesh.vbo);
    }
    bindVertexLayout(mesh.vao, mesh.vbo, verts);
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
        glm::vec3 rn = rotY(n);
        glm::vec3 shade = col * FACE_SHADE[f];
        auto push = [&](int ci) {
            const int* k = FACE_CORNERS[f][ci];
            int su = (k[0]*u.x + k[1]*u.y + k[2]*u.z) ? 1 : -1;
            int sv = (k[0]*v.x + k[1]*v.y + k[2]*v.z) ? 1 : -1;
            glm::vec3 p = center + rotY(half * (n + u * float(su) + v * float(sv)));
            verts.push_back({p.x, p.y, p.z, rn.x, rn.y, rn.z,
                             0, 0, -1.0f, shade.r, shade.g, shade.b, 1.0f});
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

// Blocky first-person rifle in camera space, with recoil offset.
std::vector<Vertex> buildViewModel(float recoil) {
    std::vector<Vertex> v;
    glm::vec3 gun(0.14f, -0.14f, -0.40f);
    gun.z += recoil * 0.045f;
    gun.y += recoil * 0.015f;
    glm::vec3 metal(0.16f, 0.18f, 0.20f);
    glm::vec3 dark(0.09f, 0.10f, 0.12f);
    glm::vec3 wood(0.52f, 0.34f, 0.18f);
    glm::vec3 accent(0.95f, 0.55f, 0.15f);
    addBox(v, gun + glm::vec3(0, 0, 0.00f), glm::vec3(0.045f, 0.055f, 0.22f), metal, 0);
    addBox(v, gun + glm::vec3(0, 0.005f, -0.30f), glm::vec3(0.014f, 0.014f, 0.16f), dark, 0);
    addBox(v, gun + glm::vec3(0, -0.10f, 0.05f), glm::vec3(0.025f, 0.07f, 0.035f), dark, 0);
    addBox(v, gun + glm::vec3(0, 0.075f, -0.02f), glm::vec3(0.014f, 0.020f, 0.045f), dark, 0);
    addBox(v, gun + glm::vec3(0, 0.075f, -0.02f), glm::vec3(0.016f, 0.006f, 0.006f), accent, 0);
    addBox(v, gun + glm::vec3(0, -0.035f, 0.22f), glm::vec3(0.040f, 0.048f, 0.11f), wood, 0);
    addBox(v, gun + glm::vec3(0.03f, -0.08f, -0.10f), glm::vec3(0.030f, 0.035f, 0.06f), wood, 0);
    return v;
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

bool inRect(int mx, int my, float x, float y, float w, float h) {
    return mx >= x && mx <= x + w && my >= y && my <= y + h;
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

    SDL_Window* win = SDL_CreateWindow("AKill",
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

    // ---- Shaders ----
    const char* worldVS = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in float aLayer;
layout(location=4) in vec3 aColor;
layout(location=5) in float aShade;
uniform mat4 uVP;
uniform vec3 uCamPos;
out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out vec2 vUV;
out float vShade;
flat out int vLayer;
out float vDist;
void main() {
    gl_Position = uVP * vec4(aPos, 1.0);
    vColor = aColor;
    vNormal = aNormal;
    vWorldPos = aPos;
    vUV = aUV;
    vLayer = int(aLayer + 0.5);
    vShade = aShade;
    vDist = length(aPos - uCamPos);
})";
    const char* worldFS = R"(
#version 330 core
uniform sampler2DArray uBlocks;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
uniform vec3 uSunDir;
uniform float uSeams;
in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in vec2 vUV;
in float vShade;
flat in int vLayer;
in float vDist;
out vec4 outColor;
void main() {
    vec3 base = vLayer < 0 ? vColor
                           : texture(uBlocks, vec3(vUV, float(vLayer))).rgb * vColor;
    vec3 n = normalize(vNormal);
    float diff = max(dot(n, normalize(uSunDir)), 0.0);
    float light = 0.70 + 0.30 * diff;
    vec3 an = abs(n);
    vec2 suv = an.x > 0.5 ? vWorldPos.yz : (an.y > 0.5 ? vWorldPos.xz : vWorldPos.xy);
    vec2 f = abs(fract(suv) - 0.5);
    float edge = smoothstep(0.46, 0.495, max(f.x, f.y));
    vec3 col = base * light * vShade * (1.0 - uSeams * edge);
    float fog = clamp((vDist - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    outColor = vec4(mix(col, uFogColor, fog * fog), 1.0);
})";
    GLuint worldProg = linkProgram(worldVS, worldFS);
    GLint uVP = glGetUniformLocation(worldProg, "uVP");
    GLint uCamPos = glGetUniformLocation(worldProg, "uCamPos");
    GLint uFogColor = glGetUniformLocation(worldProg, "uFogColor");
    GLint uFogStart = glGetUniformLocation(worldProg, "uFogStart");
    GLint uFogEnd = glGetUniformLocation(worldProg, "uFogEnd");
    GLint uSunDir = glGetUniformLocation(worldProg, "uSunDir");
    GLint uSeams = glGetUniformLocation(worldProg, "uSeams");
    GLint uBlocks = glGetUniformLocation(worldProg, "uBlocks");

    BlockTextures blockTex;
    if (!blockTex.load("assets/blocks")) {
        std::fprintf(stderr, "Failed to load block textures from assets/blocks\n");
        return 1;
    }
    std::printf("Loaded %d Minecraft block textures\n", TEX_COUNT);

    GLuint skyProg = linkProgram(R"(
#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.99999, 1.0);
})", R"(
#version 330 core
uniform vec2 uRes;
uniform vec3 uHorizon;
uniform vec3 uZenith;
out vec4 outColor;
void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    float t = pow(clamp(uv.y, 0.0, 1.0), 0.75);
    vec3 col = mix(uHorizon, uZenith, t);
    float sun = pow(max(0.0, 1.0 - length((uv - vec2(0.74, 0.80)) * vec2(uRes.x/uRes.y, 1.0)) * 1.8), 10.0);
    col += vec3(1.0, 0.92, 0.72) * sun * 0.55;
    outColor = vec4(col, 1.0);
})");
    GLuint emptyVAO = 0;
    glGenVertexArrays(1, &emptyVAO);

    ui::Renderer ui;
    const char* fontPath = "/usr/share/fonts/noto/NotoSans-Regular.ttf";
    if (!ui.init(fontPath)) {
        fontPath = "/usr/share/fonts/gnu-free/FreeSans.otf";
        if (!ui.init(fontPath)) { std::fprintf(stderr, "Font load failed\n"); return 1; }
    }
    std::printf("Font: %s\n", fontPath);

    GLuint playerVAO = 0, playerVBO = 0, weaponVAO = 0, weaponVBO = 0;
    auto createDynamicMesh = [](GLuint& vao, GLuint& vbo) {
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        constexpr GLsizei S = sizeof(Vertex);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, S, (void*)0);
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, S, (void*)(3 * sizeof(float)));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, S, (void*)(6 * sizeof(float)));
        glEnableVertexAttribArray(3); glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, S, (void*)(8 * sizeof(float)));
        glEnableVertexAttribArray(4); glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, S, (void*)(9 * sizeof(float)));
        glEnableVertexAttribArray(5); glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, S, (void*)(12 * sizeof(float)));
        glBindVertexArray(0);
    };
    createDynamicMesh(playerVAO, playerVBO);
    createDynamicMesh(weaponVAO, weaponVBO);

    // ---- World ----
    std::printf("Generating world (seed %u)...\n", WORLD_SEED);
    World world;
    world.generate(WORLD_SEED);

    // ---- Runtime state ----
    Screen screen = Screen::MENU;
    std::string menuStatus = "READY TO DEPLOY";
    ENetHost* client = nullptr;
    ENetPeer* peer = nullptr;
    bool enetReady = false;
    bool enetInit = false;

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
    float recoil = 0.0f;
    uint8_t myHealth = MAX_HEALTH;
    uint8_t myAmmo = MAG_SIZE;
    bool myAlive = true;
    std::deque<PendingInput> pending;
    std::unordered_map<uint32_t, RemotePlayer> remotes;
    std::deque<KillFeedEntry> killFeed;

    std::unordered_map<uint64_t, ChunkMesh> chunks;
    auto chunkKey = [](int cx, int cz) -> uint64_t {
        return (uint64_t(cz) << 32) | uint32_t(cx);
    };

    auto connectToServer = [&]() {
        if (enetReady) return;
        if (!enetInit) {
            if (enet_initialize() != 0) {
                menuStatus = "ENET INIT FAILED";
                return;
            }
            std::atexit(enet_deinitialize);
            enetInit = true;
        }
        ENetAddress addr;
        enet_address_set_host(&addr, "127.0.0.1");
        addr.port = SERVER_PORT;
        client = enet_host_create(nullptr, 1, 2, 0, 0);
        if (!client) { menuStatus = "CLIENT HOST FAILED"; return; }
        peer = enet_host_connect(client, &addr, 2, 0);
        if (!peer) { enet_host_destroy(client); client = nullptr; menuStatus = "CONNECT FAILED"; return; }
        enetReady = true;
        menuStatus = "CONNECTING TO 127.0.0.1...";
    };

    auto disconnectFromServer = [&]() {
        if (enetReady) {
            if (peer) enet_peer_disconnect_now(peer, 0);
            enet_host_destroy(client);
            client = nullptr;
            peer = nullptr;
            enetReady = false;
        }
        myId = 0;
        remotes.clear();
        pending.clear();
        killFeed.clear();
        inputSeq = 0;
        shotId = 0;
        myHealth = MAX_HEALTH;
        myAmmo = MAG_SIZE;
        myAlive = true;
        reloadingUntil = 0.0;
        SDL_SetRelativeMouseMode(SDL_FALSE);
        screen = Screen::MENU;
        menuStatus = "DISCONNECTED";
    };

    glEnable(GL_DEPTH_TEST);

    bool running = true;
    double lastTime = nowSeconds();
    double accum = 0.0;
    double fpsTimer = 0.0;
    int fpsFrames = 0;
    float fps = 0.0f;

    while (running) {
        double now = nowSeconds();
        double dt = std::min(now - lastTime, 0.1);
        lastTime = now;

        int winW = WINDOW_W, winH = WINDOW_H;
        SDL_GetWindowSize(win, &winW, &winH);
        float cx = winW * 0.5f, cy = winH * 0.5f;

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = false;
            else if (ev.type == SDL_WINDOWEVENT &&
                     ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                glViewport(0, 0, ev.window.data1, ev.window.data2);
            } else if (ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_ESCAPE) {
                if (screen == Screen::PLAYING) {
                    screen = Screen::PAUSED;
                    SDL_SetRelativeMouseMode(SDL_FALSE);
                } else if (screen == Screen::PAUSED) {
                    screen = Screen::PLAYING;
                    SDL_SetRelativeMouseMode(SDL_TRUE);
                }
            } else if (ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_RETURN &&
                       screen == Screen::MENU) {
                connectToServer();
            } else if (ev.type == SDL_MOUSEMOTION &&
                       screen == Screen::PLAYING &&
                       SDL_GetRelativeMouseMode() == SDL_TRUE) {
                yaw   += ev.motion.xrel * SENSITIVITY;
                pitch -= ev.motion.yrel * SENSITIVITY;
                pitch = std::clamp(pitch, -1.54f, 1.54f);
            } else if (ev.type == SDL_MOUSEBUTTONDOWN && ev.button.button == SDL_BUTTON_LEFT) {
                int mx = ev.button.x, my = ev.button.y;
                if (screen == Screen::MENU) {
                    if (inRect(mx, my, cx - 120, winH * 0.52f, 240, 56))
                        connectToServer();
                } else if (screen == Screen::PAUSED) {
                    if (inRect(mx, my, cx - 120, winH * 0.48f, 240, 52)) {
                        screen = Screen::PLAYING;
                        SDL_SetRelativeMouseMode(SDL_TRUE);
                    } else if (inRect(mx, my, cx - 120, winH * 0.58f, 240, 52)) {
                        disconnectFromServer();
                    }
                } else if (screen == Screen::PLAYING &&
                           SDL_GetRelativeMouseMode() == SDL_FALSE) {
                    SDL_SetRelativeMouseMode(SDL_TRUE);
                }
            }
        }

        // ---- Network events ----
        if (enetReady && client) {
            ENetEvent nev;
            while (enet_host_service(client, &nev, 0) > 0) {
                if (nev.type == ENET_EVENT_TYPE_CONNECT) {
                    screen = Screen::PLAYING;
                    menuStatus = "CONNECTED";
                    SDL_SetRelativeMouseMode(SDL_TRUE);
                    std::printf("Connected to server\n");
                } else if (nev.type == ENET_EVENT_TYPE_DISCONNECT) {
                    disconnectFromServer();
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
        }

        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        bool playing = (screen == Screen::PLAYING && myId != 0);

        // ---- Reload + firing + prediction ----
        if (playing) {
            if (myAlive) {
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
                    recoil = std::min(1.0f, recoil + 0.45f);
                }
            }
        }
        recoil = std::max(0.0f, recoil - float(dt) * 4.0f);

        accum += dt;
        while (accum >= TICK_DT) {
            InputState in = playing ? readInput(yaw, pitch, keys) : InputState{};
            prevLocalPos = local.pos;
            if (playing) {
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
        if (screen == Screen::MENU) {
            yaw += float(dt) * 0.08f;
        }
        float alpha = float(std::clamp(accum / TICK_DT, 0.0, 1.0));
        float eyeOffset = (playing && (keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_C]))
                          ? CROUCH_EYE : EYE_OFFSET;
        glm::vec3 eye = glm::mix(prevLocalPos, local.pos, alpha)
                        + glm::vec3(0.0f, eyeOffset, 0.0f);
        glm::mat4 view = glm::lookAt(eye, eye + aimDirection(yaw, pitch), glm::vec3(0, 1, 0));
        glm::mat4 proj = glm::perspective(glm::radians(75.0f),
                                         float(winW) / float(winH), 0.05f, 240.0f);
        glm::mat4 vp = proj * view;
        auto planes = frustumPlanes(vp);

        // ---- Clear + render sky ----
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glDisable(GL_DEPTH_TEST);
        glUseProgram(skyProg);
        glUniform2f(glGetUniformLocation(skyProg, "uRes"), float(winW), float(winH));
        glUniform3fv(glGetUniformLocation(skyProg, "uHorizon"), 1, glm::value_ptr(FOG_COLOR));
        glUniform3f(glGetUniformLocation(skyProg, "uZenith"), 0.22f, 0.44f, 0.78f);
        glBindVertexArray(emptyVAO);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glEnable(GL_DEPTH_TEST);

        // ---- Render world ----
        glUseProgram(worldProg);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, blockTex.texture());
        glUniform1i(uBlocks, 0);
        glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vp));
        glUniform3fv(uCamPos, 1, glm::value_ptr(eye));
        glUniform3fv(uFogColor, 1, glm::value_ptr(FOG_COLOR));
        glUniform1f(uFogStart, FOG_START);
        glUniform1f(uFogEnd, FOG_END);
        glUniform3fv(uSunDir, 1, glm::value_ptr(SUN_DIR));
        glUniform1f(uSeams, 0.10f);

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

        // ---- Render remote players ----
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

        // ---- Render weapon viewmodel ----
        if (playing && myAlive) {
            auto vm = buildViewModel(recoil);
            glClear(GL_DEPTH_BUFFER_BIT);
            glm::mat4 vmVP = glm::perspective(glm::radians(65.0f),
                                             float(winW) / float(winH), 0.01f, 10.0f);
            glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vmVP));
            glUniform3f(uCamPos, 0, 0, 0);
            glUniform1f(uSeams, 0.0f);
            bindVertexLayout(weaponVAO, weaponVBO, vm, GL_DYNAMIC_DRAW);
            glBindVertexArray(weaponVAO);
            glDrawArrays(GL_TRIANGLES, 0, GLsizei(vm.size()));
        }

        // ---- UI ----
        ui.begin(winW, winH);

        if (screen == Screen::PLAYING && myId != 0) {
            // Damage / death fullscreen tints
            if (now < damageFlashUntil)
                ui.rect(0, 0, float(winW), float(winH), {0.8f, 0, 0, 0.18f});

            // Top-left status panel
            ui.rect(20, 20, 230, 74, PANEL);
            ui.rect(20, 20, 4, 74, ACCENT);
            ui.text("AKILL // ARENA 01", 34, 28, 18, WHITE);
            ui.text("PLAYERS  " + std::to_string(remotes.size() + 1), 34, 54, 15, MUTED);
            ui.text("FPS  " + std::to_string(int(fps)), 160, 54, 15, MUTED);

            // Compass
            ui.rect(cx - 220, 20, 440, 32, {0.02f,0.03f,0.05f,0.55f});
            float deg = std::fmod(yaw * 180.0f / 3.14159265f + 360.0f, 360.0f);
            for (int d = 0; d < 360; d += 15) {
                float diff = d - deg;
                if (diff > 180) diff -= 360;
                if (diff < -180) diff += 360;
                if (std::abs(diff) > 95) continue;
                float x = cx + diff * 2.2f;
                std::string lbl = (d == 0) ? "N" : (d == 90) ? "E" :
                                  (d == 180) ? "S" : (d == 270) ? "W" : "|";
                ui.text(lbl, x, 25, (lbl.size() == 1 && std::isalpha(lbl[0])) ? 17 : 13,
                        (std::isalpha(lbl[0]) ? WHITE : MUTED), 1);
            }
            ui.rect(cx - 1, 46, 2, 10, ACCENT);

            // Kill feed (top-right, real text)
            for (size_t i = 0; i < killFeed.size(); ++i) {
                const auto& kf = killFeed[killFeed.size() - 1 - i];
                float y = 20.0f + float(i) * 30.0f;
                ui.rect(winW - 274, y, 254, 26, PANEL);
                glm::vec3 kc = PALETTE[kf.killer % 8];
                glm::vec3 vc = PALETTE[kf.victim % 8];
                ui.rect(winW - 268, y + 6, 12, 12, {kc.r, kc.g, kc.b, 1});
                ui.text("#" + std::to_string(kf.killer), winW - 250, y + 4, 16, WHITE);
                ui.text("ELIMINATED", winW - 196, y + 5, 13, ACCENT);
                ui.text("#" + std::to_string(kf.victim), winW - 112, y + 4, 16, WHITE);
                ui.rect(winW - 48, y + 6, 12, 12, {vc.r, vc.g, vc.b, 1});
            }

            // Crosshair + hitmarker
            ui.rect(cx - 9, cy - 1, 5, 2, {1,1,1,0.9f});
            ui.rect(cx + 4, cy - 1, 5, 2, {1,1,1,0.9f});
            ui.rect(cx - 1, cy - 9, 2, 5, {1,1,1,0.9f});
            ui.rect(cx - 1, cy + 4, 2, 5, {1,1,1,0.9f});
            if (now < hitmarkerUntil) {
                glm::vec4 hc(1.0f, 0.25f, 0.25f, 1.0f);
                ui.rect(cx - 14, cy - 14, 4, 4, hc);
                ui.rect(cx + 10, cy - 14, 4, 4, hc);
                ui.rect(cx - 14, cy + 10, 4, 4, hc);
                ui.rect(cx + 10, cy + 10, 4, 4, hc);
            }

            // Health panel
            ui.rect(20, winH - 96, 240, 76, PANEL);
            ui.rect(20, winH - 96, 4, 76, ACCENT);
            ui.text("HEALTH", 34, winH - 90, 14, MUTED);
            ui.text(std::to_string(myHealth), 214, winH - 94, 30, WHITE, 2);
            ui.rect(34, winH - 52, 212, 16, {0.10f,0.12f,0.14f,0.9f});
            float hpFrac = float(myHealth) / float(MAX_HEALTH);
            ui.rect(34, winH - 52, 212 * hpFrac, 16,
                    hpFrac < 0.35f ? glm::vec4(0.95f,0.20f,0.20f,1)
                                   : glm::vec4(0.25f,0.85f,0.35f,1));

            // Weapon / ammo panel
            ui.rect(winW - 260, winH - 96, 240, 76, PANEL);
            ui.rect(winW - 24, winH - 96, 4, 76, ACCENT);
            ui.text("AR-1  //  ASSAULT", winW - 246, winH - 90, 14, MUTED);
            ui.text(std::to_string(myAmmo), winW - 92, winH - 68, 36, WHITE, 2);
            ui.text("/ 120", winW - 84, winH - 56, 18, MUTED);
            if (reloadingUntil > now) {
                float frac = 1.0f - float((reloadingUntil - now) / RELOAD_TIME);
                ui.text("RELOADING", winW - 246, winH - 46, 13, ACCENT);
                ui.rect(winW - 246, winH - 28, 210, 4, {0.1f,0.1f,0.1f,0.9f});
                ui.rect(winW - 246, winH - 28, 210 * frac, 4, ACCENT);
            }

            // Death overlay
            if (!myAlive) {
                ui.rect(0, 0, float(winW), float(winH), {0.55f, 0, 0, 0.28f});
                ui.rect(cx - 190, cy - 60, 380, 110, PANEL);
                ui.rect(cx - 190, cy - 60, 380, 4, ACCENT);
                ui.text("ELIMINATED", cx, cy - 40, 38, WHITE, 1);
                ui.text("RESPAWNING...", cx, cy + 12, 18, MUTED, 1);
            }
        }

        if (screen == Screen::MENU) {
            ui.rect(0, 0, float(winW), float(winH), {0.02f, 0.03f, 0.05f, 0.80f});
            ui.rect(cx - 260, cy - 180, 520, 380, {0.03f, 0.04f, 0.07f, 0.92f});
            ui.rect(cx - 260, cy - 180, 520, 6, ACCENT);
            ui.text("AKILL", cx, cy - 150, 76, WHITE, 1);
            ui.text("BATTLE ROYALE  //  BLOCKY EDITION", cx, cy - 58, 16, ACCENT, 1);

            int mx = 0, my = 0;
            SDL_GetMouseState(&mx, &my);
            bool hov = inRect(mx, my, cx - 120, winH * 0.52f, 240, 56);
            ui.rect(cx - 120, winH * 0.52f, 240, 56,
                    hov ? glm::vec4(1.0f, 0.62f, 0.22f, 1.0f) : ACCENT);
            ui.text("PLAY", cx, winH * 0.52f + 13, 26, {0.05f,0.05f,0.07f,1}, 1);

            ui.text(menuStatus, cx, winH * 0.52f + 72, 15,
                    menuStatus == "CONNECTING TO 127.0.0.1..." ? ACCENT : MUTED, 1);
            ui.text("WASD MOVE   SHIFT SPRINT   CTRL CROUCH   SPACE JUMP",
                    cx, cy + 130, 13, MUTED, 1);
            ui.text("LMB FIRE   R RELOAD   ESC PAUSE", cx, cy + 152, 13, MUTED, 1);
            if (sim.enabled())
                ui.text("NET SIM: " + std::to_string(int(latencyMs)) + "ms  LOSS " +
                        std::to_string(int(lossRate * 100)) + "%",
                        cx, cy + 178, 12, ACCENT, 1);
        }

        if (screen == Screen::PAUSED) {
            ui.rect(0, 0, float(winW), float(winH), {0.02f, 0.03f, 0.05f, 0.72f});
            ui.rect(cx - 180, cy - 150, 360, 320, {0.03f, 0.04f, 0.07f, 0.95f});
            ui.rect(cx - 180, cy - 150, 360, 5, ACCENT);
            ui.text("PAUSED", cx, cy - 120, 44, WHITE, 1);
            int mx = 0, my = 0;
            SDL_GetMouseState(&mx, &my);
            bool h1 = inRect(mx, my, cx - 120, winH * 0.48f, 240, 52);
            bool h2 = inRect(mx, my, cx - 120, winH * 0.58f, 240, 52);
            ui.rect(cx - 120, winH * 0.48f, 240, 52,
                    h1 ? glm::vec4(1.0f,0.62f,0.22f,1) : ACCENT);
            ui.text("RESUME", cx, winH * 0.48f + 13, 22, {0.05f,0.05f,0.07f,1}, 1);
            ui.rect(cx - 120, winH * 0.58f, 240, 52,
                    h2 ? glm::vec4(0.45f,0.12f,0.12f,1) : glm::vec4(0.30f,0.09f,0.09f,1));
            ui.text("DISCONNECT", cx, winH * 0.58f + 13, 20, WHITE, 1);
            ui.text("ESC TO RESUME", cx, winH * 0.58f + 70, 13, MUTED, 1);
        }

        ui.render();
        SDL_GL_SwapWindow(win);

        fpsTimer += dt;
        ++fpsFrames;
        if (fpsTimer >= 1.0) {
            fps = float(fpsFrames / fpsTimer);
            std::printf("FPS: %.0f  ID: %u  HP: %u  Ammo: %u  players: %zu\n",
                        fps, myId, myHealth, myAmmo, remotes.size() + (myId ? 1 : 0));
            fpsTimer = 0.0;
            fpsFrames = 0;
        }
    }

    if (enetReady && peer) enet_peer_disconnect_now(peer, 0);
    if (enetReady && client) enet_host_destroy(client);
    SDL_GL_DeleteContext(gl);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
