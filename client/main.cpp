#include "combat.h"
#include "graphics.h"
#include "movement.h"
#include "protocol.h"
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
constexpr int   SHADOW_SIZE   = 2048;
constexpr float FOG_START     = 105.0f;
constexpr float FOG_END       = 195.0f;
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
        char log[1024];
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
        char log[1024];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Link error: %s\n", log);
        std::abort();
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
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
static const glm::vec3 PALETTE[8] = {
    {0.90f, 0.25f, 0.25f}, {0.25f, 0.55f, 0.95f},
    {0.30f, 0.80f, 0.35f}, {0.95f, 0.60f, 0.20f},
    {0.70f, 0.35f, 0.90f}, {0.20f, 0.85f, 0.85f},
    {0.95f, 0.85f, 0.25f}, {0.95f, 0.45f, 0.70f},
};

// ---- Smoothed heightfield derived from the shared voxel world ----
void buildHeightMap(const World& w, std::vector<float>& h) {
    constexpr int N = WORLD_SIZE;
    std::vector<float> src(size_t(N) * N);
    for (int z = 0; z < N; ++z)
        for (int x = 0; x < N; ++x)
            src[size_t(z) * N + x] = float(w.groundHeight(x, z)) + 0.5f;

    std::vector<float> tmp(size_t(N) * N);
    for (int pass = 0; pass < 3; ++pass) {
        for (int z = 0; z < N; ++z)
            for (int x = 0; x < N; ++x)
                tmp[size_t(z) * N + x] =
                    (src[size_t(z) * N + std::max(0, x - 1)] +
                     2.0f * src[size_t(z) * N + x] +
                     src[size_t(z) * N + std::min(N - 1, x + 1)]) * 0.25f;
        for (int z = 0; z < N; ++z)
            for (int x = 0; x < N; ++x)
                src[size_t(z) * N + x] =
                    (tmp[size_t(std::max(0, z - 1)) * N + x] +
                     2.0f * tmp[size_t(z) * N + x] +
                     tmp[size_t(std::min(N - 1, z + 1)) * N + x]) * 0.25f;
    }
    h = std::move(src);
}

float sampleH(const std::vector<float>& h, float x, float z) {
    x = std::clamp(x, 0.0f, float(WORLD_SIZE - 1));
    z = std::clamp(z, 0.0f, float(WORLD_SIZE - 1));
    int x0 = int(x), z0 = int(z);
    int x1 = std::min(x0 + 1, WORLD_SIZE - 1);
    int z1 = std::min(z0 + 1, WORLD_SIZE - 1);
    float tx = x - x0, tz = z - z0;
    return (h[size_t(z0)*WORLD_SIZE + x0]*(1-tx) + h[size_t(z0)*WORLD_SIZE + x1]*tx)*(1-tz)
         + (h[size_t(z1)*WORLD_SIZE + x0]*(1-tx) + h[size_t(z1)*WORLD_SIZE + x1]*tx)*tz;
}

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
    return 1.0f - 0.10f * float(occ);
}

int smoothLayer(Block b) {
    switch (b) {
        case GRASS:          return SMOOTH_GRASS;
        case DIRT:           return SMOOTH_DIRT;
        case STONE:          return SMOOTH_ROCK;
        case CONCRETE:       return SMOOTH_BRICK;
        case WOOD:           return SMOOTH_WOOD;
        case SAND:           return SMOOTH_SAND;
        case ASPHALT:        return SMOOTH_ASPHALT;
        case ROOF:           return SMOOTH_RED;
        case TREE:           return SMOOTH_WOOD;
        case CONTAINER_RED:  return SMOOTH_RED;
        case CONTAINER_BLUE: return SMOOTH_BLUE;
        case WHITE_WALL:     return SMOOTH_WHITE;
        default:             return SMOOTH_ROCK;
    }
}

void addTreeMesh(std::vector<Vertex>& v, const TreePos& t) {
    glm::vec3 base(t.x, t.y - 0.2f, t.z);
    addSmoothCylinder(v, base, base + glm::vec3(0, 4.2f * t.scale, 0),
                      0.28f * t.scale, 0.18f * t.scale, glm::vec3(0.28f,0.20f,0.13f), 10);
    glm::vec3 leaf(0.19f, 0.38f, 0.18f);
    addSmoothCone(v, base + glm::vec3(0, 2.0f * t.scale, 0),
                  2.3f * t.scale, 3.2f * t.scale, leaf, 10);
    addSmoothCone(v, base + glm::vec3(0, 3.6f * t.scale, 0),
                  1.8f * t.scale, 2.8f * t.scale, leaf * 1.12f, 10);
    addSmoothCone(v, base + glm::vec3(0, 5.0f * t.scale, 0),
                  1.2f * t.scale, 2.2f * t.scale, leaf * 1.22f, 10);
}

// Smoothed vertex normal for structure blocks: average the exposed face
// normals meeting at a corner so boxes read as softly rounded shapes.
glm::vec3 smoothVoxelNormal(const World& w, int face, int x, int y, int z, const int c[3]) {
    glm::vec3 n(FACE_N[face][0], FACE_N[face][1], FACE_N[face][2]);
    glm::vec3 u(FACE_U[face][0], FACE_U[face][1], FACE_U[face][2]);
    glm::vec3 v(FACE_V[face][0], FACE_V[face][1], FACE_V[face][2]);
    int su = (c[0]*u.x + c[1]*u.y + c[2]*u.z) ? 1 : -1;
    int sv = (c[0]*v.x + c[1]*v.y + c[2]*v.z) ? 1 : -1;
    glm::vec3 sum = n;
    if (!w.solid(x + int(n.x+u.x*su), y + int(n.y+u.y*su), z + int(n.z+u.z*su)))
        sum += u * float(su);
    if (!w.solid(x + int(n.x+v.x*sv), y + int(n.y+v.y*sv), z + int(n.z+v.z*sv)))
        sum += v * float(sv);
    return glm::normalize(sum);
}

void bindVertexLayout(GLuint vao, GLuint vbo, const std::vector<Vertex>& verts,
                      GLenum usage);
std::vector<std::vector<TreePos>> treeBuckets;

void buildSmoothChunk(const World& w, const std::vector<float>& hmap,
                      int cx, int cz, ChunkMesh& mesh) {
    std::vector<Vertex> verts;
    int x0 = cx * CHUNK_SIZE, z0 = cz * CHUNK_SIZE;

    // 1. Continuous heightfield terrain with analytic smooth normals.
    for (int z = z0; z < z0 + CHUNK_SIZE; ++z) {
        for (int x = x0; x < x0 + CHUNK_SIZE; ++x) {
            float y00 = sampleH(hmap, float(x), float(z));
            float y10 = sampleH(hmap, float(x + 1), float(z));
            float y01 = sampleH(hmap, float(x), float(z + 1));
            float y11 = sampleH(hmap, float(x + 1), float(z + 1));
            auto terrainVert = [&](float px, float pz, float py) {
                glm::vec3 n = glm::normalize(glm::vec3(
                    sampleH(hmap, px - 0.6f, pz) - sampleH(hmap, px + 0.6f, pz),
                    1.2f,
                    sampleH(hmap, px, pz - 0.6f) - sampleH(hmap, px, pz + 0.6f)));
                pushVert(verts, glm::vec3(px, py, pz), n,
                         px * 0.28f, pz * 0.28f, LAYER_TERRAIN,
                         glm::vec3(1.0f));
            };
            terrainVert(float(x),   float(z),   y00);
            terrainVert(float(x),   float(z+1), y01);
            terrainVert(float(x+1), float(z+1), y11);
            terrainVert(float(x),   float(z),   y00);
            terrainVert(float(x+1), float(z+1), y11);
            terrainVert(float(x+1), float(z),   y10);
        }
    }

    // 2. Structures & props: smoothed voxel surfaces with blended normals.
    for (int y = 0; y < WORLD_HEIGHT; ++y)
        for (int z = z0; z < z0 + CHUNK_SIZE; ++z)
            for (int x = x0; x < x0 + CHUNK_SIZE; ++x) {
                Block b = w.get(x, y, z);
                if (b == AIR) continue;
                if (float(y) + 1.0f < sampleH(hmap, x + 0.5f, z + 0.5f))
                    continue; // buried under smooth terrain
                int layer = smoothLayer(b);
                for (int f = 0; f < 6; ++f) {
                    if (w.solid(x + FACE_N[f][0], y + FACE_N[f][1], z + FACE_N[f][2]))
                        continue;
                    auto push = [&](int ci) {
                        const int* c = FACE_CORNERS[f][ci];
                        float su = float(c[0]*FACE_U[f][0] + c[1]*FACE_U[f][1] + c[2]*FACE_U[f][2]);
                        float sv = float(c[0]*FACE_V[f][0] + c[1]*FACE_V[f][1] + c[2]*FACE_V[f][2]);
                        float ao = vertexAO(w, f, x, y, z, c);
                        glm::vec3 n = smoothVoxelNormal(w, f, x, y, z, c);
                        pushVert(verts, glm::vec3(x + c[0], y + c[1], z + c[2]),
                                 n, su * 0.75f, (1.0f - sv) * 0.75f, layer,
                                 glm::vec3(1.0f), ao);
                    };
                    push(0); push(1); push(2);
                    push(0); push(2); push(3);
                }
            }

    // 3. Smooth trees whose trunks are solid world blocks (cover + collision).
    const auto& bucket = treeBuckets[size_t(cz) * WORLD_CHUNKS + cx];
    for (const auto& t : bucket) addTreeMesh(verts, t);

    if (!mesh.vao) {
        glGenVertexArrays(1, &mesh.vao);
        glGenBuffers(1, &mesh.vbo);
    }
    bindVertexLayout(mesh.vao, mesh.vbo, verts, GL_STATIC_DRAW);
    mesh.count = GLsizei(verts.size());
    mesh.dirty = false;
}

void bindVertexLayout(GLuint vao, GLuint vbo, const std::vector<Vertex>& verts,
                      GLenum usage = GL_STATIC_DRAW) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(Vertex)),
                 verts.data(), usage);
    constexpr GLsizei S = sizeof(Vertex);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, S, (void*)0);
    glEnableVertexAttribArray(1); glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, S, (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, S, (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(3); glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, S, (void*)(8 * sizeof(float)));
    glEnableVertexAttribArray(4); glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, S, (void*)(9 * sizeof(float)));
    glEnableVertexAttribArray(5); glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, S, (void*)(12 * sizeof(float)));
    glBindVertexArray(0);
}

void addSmoothPlayer(std::vector<Vertex>& v, const glm::vec3& pos, float yaw, uint32_t id) {
    glm::vec3 col = PALETTE[id % 8];
    glm::vec3 skin(0.86f, 0.72f, 0.58f);
    glm::vec3 pants(0.16f, 0.20f, 0.28f);
    glm::vec3 boots(0.10f, 0.10f, 0.12f);
    float c = std::cos(yaw), s = std::sin(yaw);
    auto rot = [&](const glm::vec3& p) {
        return glm::vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    };
    for (float side : {-0.13f, 0.13f}) {
        addSmoothCapsule(v, pos + rot(glm::vec3(side, -0.90f, 0)), 0.10f, 0.40f, pants);
        addSmoothSphere(v, pos + rot(glm::vec3(side, -0.86f, -0.04f)), 0.105f, boots, 10, 5);
        addSmoothCapsule(v, pos + rot(glm::vec3(side * 2.2f, -0.38f, 0)), 0.085f, 0.40f, col);
    }
    addSmoothCapsule(v, pos + glm::vec3(0, -0.42f, 0), 0.24f, 0.54f, col);
    addSmoothSphere(v, pos + glm::vec3(0, 0.56f, 0), 0.21f, skin, 16, 10);
    // Simple hair cap for silhouette
    addSmoothSphere(v, pos + glm::vec3(0, 0.63f, 0.02f), 0.205f, glm::vec3(0.12f,0.10f,0.09f), 14, 6);
}

std::vector<Vertex> buildSmoothViewModel(float recoil) {
    std::vector<Vertex> v;
    glm::vec3 gun(0.15f, -0.15f, -0.42f);
    gun.z += recoil * 0.045f;
    gun.y += recoil * 0.015f;
    glm::vec3 metal(0.16f, 0.18f, 0.21f);
    glm::vec3 dark(0.08f, 0.09f, 0.11f);
    glm::vec3 polymer(0.22f, 0.23f, 0.25f);
    glm::vec3 accent(0.95f, 0.55f, 0.15f);

    addSmoothBox(v, gun + glm::vec3(0, 0, 0.00f), glm::vec3(0.036f, 0.048f, 0.20f), metal);
    addSmoothBox(v, gun + glm::vec3(0, -0.012f, 0.24f), glm::vec3(0.030f, 0.040f, 0.11f), polymer);
    addSmoothCylinder(v, gun + glm::vec3(0, 0.006f, -0.16f),
                      gun + glm::vec3(0, 0.006f, -0.46f), 0.017f, 0.013f, dark);
    addSmoothCylinder(v, gun + glm::vec3(0, 0.006f, -0.16f),
                      gun + glm::vec3(0, 0.006f, -0.34f), 0.025f, 0.023f, polymer);
    addSmoothBox(v, gun + glm::vec3(0, -0.095f, 0.04f), glm::vec3(0.022f, 0.065f, 0.035f), dark);
    addSmoothCylinder(v, gun + glm::vec3(0, 0.055f, -0.02f),
                      gun + glm::vec3(0, 0.055f, -0.12f), 0.020f, 0.020f, dark);
    addSmoothCylinder(v, gun + glm::vec3(0, 0.055f, -0.115f),
                      gun + glm::vec3(0, 0.055f, -0.125f), 0.022f, 0.022f, accent);
    addSmoothCylinder(v, gun + glm::vec3(0.005f, -0.09f, 0.10f),
                      gun + glm::vec3(0.01f, -0.16f, 0.14f), 0.022f, 0.024f, polymer);
    return v;
}

GLuint buildMinimapTexture(const World& w) {
    constexpr int M = 256;
    std::vector<uint8_t> px(size_t(M) * M * 4);
    for (int y = 0; y < M; ++y) {
        for (int x = 0; x < M; ++x) {
            int wx = x * WORLD_SIZE / M, wz = y * WORLD_SIZE / M;
            int gh = w.groundHeight(wx, wz);
            Block b = (gh >= 0) ? w.get(wx, gh, wz) : AIR;
            glm::vec3 c(0.30f, 0.55f, 0.30f);
            if (gh < int(SEA_LEVEL) + 1) c = glm::vec3(0.10f, 0.30f, 0.52f);
            else if (b == SAND)  c = glm::vec3(0.78f, 0.71f, 0.50f);
            else if (b == ASPHALT || b == CONCRETE || b == WHITE_WALL)
                                 c = glm::vec3(0.48f, 0.47f, 0.45f);
            else if (b == ROOF || b == CONTAINER_RED)
                                 c = glm::vec3(0.65f, 0.30f, 0.25f);
            else if (b == TREE)  c = glm::vec3(0.16f, 0.36f, 0.20f);
            else if (b == STONE) c = glm::vec3(0.45f, 0.45f, 0.47f);
            c *= 0.82f + 0.35f * std::clamp(float(gh) / 26.0f, 0.0f, 1.0f);
            size_t i = (size_t(y) * M + x) * 4;
            px[i] = uint8_t(std::clamp(c.r, 0.0f, 1.0f) * 255.0f);
            px[i+1] = uint8_t(std::clamp(c.g, 0.0f, 1.0f) * 255.0f);
            px[i+2] = uint8_t(std::clamp(c.b, 0.0f, 1.0f) * 255.0f);
            px[i+3] = 255;
        }
    }
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, M, M, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return tex;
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

    // ---- Shaders: main PBR-lite + shadow map + sky ----
    const char* worldVS = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in float aLayer;
layout(location=4) in vec3 aColor;
layout(location=5) in float aShade;
uniform mat4 uVP;
uniform mat4 uLightVP;
uniform vec3 uCamPos;
out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out vec2 vUV;
out float vShade;
flat out int vLayer;
out float vDist;
out vec4 vShadowPos;
void main() {
    gl_Position = uVP * vec4(aPos, 1.0);
    vColor = aColor;
    vNormal = aNormal;
    vWorldPos = aPos;
    vUV = aUV;
    vLayer = int(aLayer + 0.5);
    vShade = aShade;
    vDist = length(aPos - uCamPos);
    vShadowPos = uLightVP * vec4(aPos, 1.0);
})";
    const char* worldFS = R"(
#version 330 core
uniform sampler2DArray uBlocks;
uniform sampler2D uShadowMap;
uniform vec3 uCamPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
uniform vec3 uSunDir;
in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in vec2 vUV;
in float vShade;
flat in int vLayer;
in float vDist;
in vec4 vShadowPos;
out vec4 outColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
float noise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.0-2.0*f);
    return mix(mix(hash21(i), hash21(i+vec2(1,0)), f.x),
               mix(hash21(i+vec2(0,1)), hash21(i+vec2(1,1)), f.x), f.y);
}
void main() {
    vec3 n = normalize(vNormal);
    vec3 sun = normalize(uSunDir);
    vec3 base;
    if (vLayer == -2) {
        // Continuous terrain splat: grass on flats, dirt on slopes, rock on steep faces.
        float slope = 1.0 - clamp(n.y, 0.0, 1.0);
        float n1 = noise2(vWorldPos.xz * 0.09);
        float rock = smoothstep(0.30, 0.58, slope + n1 * 0.10);
        float dirt = smoothstep(0.10, 0.30, slope) * (1.0 - rock) + smoothstep(0.62, 0.85, n1) * 0.25;
        vec3 g = texture(uBlocks, vec3(vUV, float(0))).rgb;
        vec3 d = texture(uBlocks, vec3(vUV * 1.3, float(1))).rgb;
        vec3 r = texture(uBlocks, vec3(vUV * 0.7, float(2))).rgb;
        vec3 s = texture(uBlocks, vec3(vUV * 1.1, float(6))).rgb;
        base = mix(mix(g, d, dirt), r, rock);
        float beach = 1.0 - smoothstep(5.0, 7.5, vWorldPos.y);
        base = mix(base, s, beach);
        base *= 0.88 + 0.24 * noise2(vWorldPos.xz * 0.018);
    } else if (vLayer < 0) {
        base = vColor;
    } else {
        base = texture(uBlocks, vec3(vUV, float(vLayer))).rgb * vColor;
    }

    // Soft PCF directional shadow.
    vec3 sc = vShadowPos.xyz / vShadowPos.w * 0.5 + 0.5;
    float shadow = 1.0;
    if (sc.z <= 1.0 && sc.z > 0.0 &&
        sc.x > 0.001 && sc.x < 0.999 && sc.y > 0.001 && sc.y < 0.999) {
        float bias = max(0.0012 * (1.0 - dot(n, sun)), 0.0004);
        float occ = 0.0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                occ += (sc.z - bias > texture(uShadowMap,
                        sc.xy + vec2(dx, dy) / 2048.0).r) ? 1.0 : 0.0;
        shadow = 1.0 - (occ / 9.0) * 0.72;
    }

    float diff = max(dot(n, sun), 0.0);
    vec3 ambient = mix(vec3(0.22, 0.25, 0.30), vec3(0.56, 0.66, 0.80),
                       0.5 + 0.5 * n.y);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 H = normalize(sun + V);
    float spec = pow(max(dot(n, H), 0.0), 40.0) * 0.16 * shadow;
    vec3 col = base * vShade * (ambient + vec3(1.02, 0.96, 0.86) * diff * shadow * 1.15)
             + vec3(1.0, 0.96, 0.88) * spec;

    float fog = clamp((vDist - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    outColor = vec4(mix(col, uFogColor, fog * fog), 1.0);
})";
    GLuint worldProg = linkProgram(worldVS, worldFS);
    GLint uVP = glGetUniformLocation(worldProg, "uVP");
    GLint uLightVP = glGetUniformLocation(worldProg, "uLightVP");
    GLint uCamPos = glGetUniformLocation(worldProg, "uCamPos");
    GLint uFogColor = glGetUniformLocation(worldProg, "uFogColor");
    GLint uFogStart = glGetUniformLocation(worldProg, "uFogStart");
    GLint uFogEnd = glGetUniformLocation(worldProg, "uFogEnd");
    GLint uSunDir = glGetUniformLocation(worldProg, "uSunDir");
    GLint uBlocks = glGetUniformLocation(worldProg, "uBlocks");
    GLint uShadowMap = glGetUniformLocation(worldProg, "uShadowMap");

    GLuint depthProg = linkProgram(R"(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uLightVP;
void main() { gl_Position = uLightVP * vec4(aPos, 1.0); })", R"(
#version 330 core
void main() { })");
    GLint dLightVP = glGetUniformLocation(depthProg, "uLightVP");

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
uniform float uTime;
out vec4 outColor;
float h21(vec2 p){ p=fract(p*vec2(127.1,311.7)); p+=dot(p,p+34.5); return fract(p.x*p.y); }
float n2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f);
    return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p){ float s=0.0,a=0.5; for(int i=0;i<5;++i){ s+=n2(p)*a; p*=2.03; a*=0.5; } return s; }
void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    float ar = uRes.x / uRes.y;
    vec2 cuv = vec2(uv.x * ar, uv.y);
    float t = pow(clamp(uv.y, 0.0, 1.0), 0.70);
    vec3 col = mix(uHorizon, uZenith, t);
    float clouds = smoothstep(0.50, 0.74, fbm(cuv * 2.6 + vec2(uTime * 0.012, 0.0)))
                   * smoothstep(0.06, 0.36, uv.y);
    col = mix(col, vec3(0.96, 0.97, 1.0), clouds * 0.70);
    float sd = length((uv - vec2(0.74, 0.82)) * vec2(ar, 1.0));
    col += vec3(1.0, 0.93, 0.76) * (pow(max(0.0, 1.0 - sd * 3.0), 12.0) * 0.50
                                  + pow(max(0.0, 1.0 - sd * 13.0), 24.0) * 1.10);
    outColor = vec4(col, 1.0);
})");
    GLuint waterProg = linkProgram(R"(
#version 330 core
layout(location=0) in vec2 aXZ;
uniform mat4 uVP;
out vec3 vWorldPos;
void main() {
    vWorldPos = vec3(aXZ.x, 4.35, aXZ.y);
    gl_Position = uVP * vec4(vWorldPos, 1.0);
})", R"(
#version 330 core
uniform vec3 uCamPos;
uniform vec3 uFogColor;
uniform vec3 uSunDir;
uniform float uTime;
uniform float uFogStart;
uniform float uFogEnd;
in vec3 vWorldPos;
out vec4 outColor;
void main() {
    vec2 p = vWorldPos.xz;
    float w1 = sin(p.x * 0.42 + uTime * 1.1) * 0.055 + sin(p.y * 0.35 - uTime * 0.8) * 0.045;
    float w2 = sin((p.x + p.y) * 0.25 + uTime * 0.6) * 0.04;
    vec3 n = normalize(vec3(w1, 1.0, w2));
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 sun = normalize(uSunDir);
    float fres = pow(1.0 - max(dot(n, V), 0.0), 4.0);
    vec3 col = mix(vec3(0.05, 0.20, 0.36), vec3(0.12, 0.42, 0.56),
                   0.45 + 0.25 * sin(p.x * 0.02 + p.y * 0.015));
    col = mix(col, vec3(0.60, 0.76, 0.92), clamp(fres * 0.80, 0.0, 0.85));
    vec3 H = normalize(sun + V);
    col += vec3(1.0, 0.96, 0.86) * pow(max(dot(n, H), 0.0), 90.0) * 0.65;
    float dist = length(vWorldPos - uCamPos);
    float fog = clamp((dist - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    outColor = vec4(mix(col, uFogColor, fog * fog), 0.88);
})");
    GLuint emptyVAO = 0;
    glGenVertexArrays(1, &emptyVAO);

    GLuint waterVAO = 0, waterVBO = 0;
    glGenVertexArrays(1, &waterVAO);
    glGenBuffers(1, &waterVBO);
    glBindVertexArray(waterVAO);
    glBindBuffer(GL_ARRAY_BUFFER, waterVBO);
    float quadXZ[12] = {0,0, 0,float(WORLD_SIZE), float(WORLD_SIZE),float(WORLD_SIZE),
                        0,0, float(WORLD_SIZE),float(WORLD_SIZE), float(WORLD_SIZE),0};
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadXZ), quadXZ, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindVertexArray(0);

    // Shadow framebuffer (depth only)
    GLuint shadowFBO = 0, shadowTex = 0;
    glGenFramebuffers(1, &shadowFBO);
    glGenTextures(1, &shadowTex);
    glBindTexture(GL_TEXTURE_2D, shadowTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE,
                 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "Shadow framebuffer incomplete\n");
        return 1;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    SmoothTextures textures;
    if (!textures.load("assets/blocks")) {
        std::fprintf(stderr, "Failed to load textures from assets/blocks\n");
        return 1;
    }
    std::printf("Loaded %d smooth texture layers\n", SMOOTH_COUNT);

    ui::Renderer ui;
    const char* fontPath = "/usr/share/fonts/noto/NotoSans-Regular.ttf";
    if (!ui.init(fontPath)) {
        fontPath = "/usr/share/fonts/gnu-free/FreeSans.otf";
        if (!ui.init(fontPath)) { std::fprintf(stderr, "Font load failed\n"); return 1; }
    }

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

    // ---- World + smooth heightfield ----
    std::printf("Generating world (seed %u)...\n", WORLD_SEED);
    World world;
    world.generate(WORLD_SEED);
    std::vector<float> heightMap;
    buildHeightMap(world, heightMap);
    treeBuckets.assign(size_t(WORLD_CHUNKS) * WORLD_CHUNKS, {});
    for (const auto& t : world.trees()) {
        int tcx = std::clamp(int(t.x / CHUNK_SIZE), 0, WORLD_CHUNKS - 1);
        int tcz = std::clamp(int(t.z / CHUNK_SIZE), 0, WORLD_CHUNKS - 1);
        treeBuckets[size_t(tcz) * WORLD_CHUNKS + tcx].push_back(t);
    }
    GLuint minimapTex = buildMinimapTexture(world);
    std::printf("Erangel island: %zu POIs, %zu trees\n",
                world.pois().size(), world.trees().size());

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
    local.pos.y = sampleH(heightMap, local.pos.x, local.pos.z) + PLAYER_HEIGHT * 0.5f;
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
            if (enet_initialize() != 0) { menuStatus = "ENET INIT FAILED"; return; }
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
            client = nullptr; peer = nullptr; enetReady = false;
        }
        myId = 0;
        remotes.clear(); pending.clear(); killFeed.clear();
        inputSeq = 0; shotId = 0;
        myHealth = MAX_HEALTH; myAmmo = MAG_SIZE; myAlive = true;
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

        // ---- Network ----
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
                    local.pos.y = sampleH(heightMap, local.pos.x, local.pos.z) + PLAYER_HEIGHT * 0.5f;
                    prevLocalPos = local.pos;
                    myHealth = MAX_HEALTH; myAmmo = MAG_SIZE; myAlive = true;
                    reloadingUntil = 0.0;
                    pending.clear(); inputSeq = 0;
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
                                r.prev = st; r.curr = st; r.seen = true;
                            } else {
                                r.prev = r.curr; r.curr = st;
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

        if (playing && myAlive) {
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
        if (screen == Screen::MENU) yaw += float(dt) * 0.08f;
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
        glm::vec3 lightPos = local.pos + SUN_DIR * 90.0f;
        glm::mat4 lightVP = glm::ortho(-65.0f, 65.0f, -65.0f, 65.0f, 1.0f, 220.0f)
                          * glm::lookAt(lightPos, local.pos, glm::vec3(0, 1, 0));

        // Prepare visible chunk list + interpolated remote players
        std::vector<std::pair<std::pair<int,int>, ChunkMesh*>> visible;
        int pcx = int(std::floor(local.pos.x / CHUNK_SIZE));
        int pcz = int(std::floor(local.pos.z / CHUNK_SIZE));
        for (int dz = -RENDER_CHUNKS; dz <= RENDER_CHUNKS; ++dz) {
            for (int dx = -RENDER_CHUNKS; dx <= RENDER_CHUNKS; ++dx) {
                int ccx = pcx + dx, ccz = pcz + dz;
                if (ccx < 0 || ccx >= WORLD_CHUNKS || ccz < 0 || ccz >= WORLD_CHUNKS) continue;
                glm::vec3 mn(float(ccx * CHUNK_SIZE), 0.0f, float(ccz * CHUNK_SIZE));
                glm::vec3 mx = mn + glm::vec3(float(CHUNK_SIZE), float(WORLD_HEIGHT), float(CHUNK_SIZE));
                if (!boxVisible(planes, mn, mx)) continue;
                ChunkMesh& m = chunks[chunkKey(ccx, ccz)];
                if (m.dirty) buildSmoothChunk(world, heightMap, ccx, ccz, m);
                if (m.count) visible.push_back({{ccx, ccz}, &m});
            }
        }
        std::vector<Vertex> playerVerts;
        for (const auto& [id, r] : remotes) {
            float t = float(std::clamp((now - r.currArrival) / TICK_DT, 0.0, 1.0));
            glm::vec3 p = glm::mix(glm::vec3(r.prev.x, r.prev.y, r.prev.z),
                                   glm::vec3(r.curr.x, r.curr.y, r.curr.z), t);
            float dyaw = std::atan2(std::sin(r.curr.yaw - r.prev.yaw),
                                    std::cos(r.curr.yaw - r.prev.yaw));
            addSmoothPlayer(playerVerts, p, r.prev.yaw + dyaw * t, id);
        }
        GLsizei playerCount = GLsizei(playerVerts.size());
        if (playerCount) {
            glBindBuffer(GL_ARRAY_BUFFER, playerVBO);
            glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(playerVerts.size() * sizeof(Vertex)),
                         playerVerts.data(), GL_DYNAMIC_DRAW);
        }

        // ---- Shadow pass ----
        glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
        glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
        glClear(GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(2.0f, 4.0f);
        glUseProgram(depthProg);
        glUniformMatrix4fv(dLightVP, 1, GL_FALSE, glm::value_ptr(lightVP));
        for (auto& [key, m] : visible) {
            glBindVertexArray(m->vao);
            glDrawArrays(GL_TRIANGLES, 0, m->count);
        }
        if (playerCount) {
            glBindVertexArray(playerVAO);
            glDrawArrays(GL_TRIANGLES, 0, playerCount);
        }
        glDisable(GL_POLYGON_OFFSET_FILL);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        // ---- Sky ----
        glViewport(0, 0, winW, winH);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glDisable(GL_DEPTH_TEST);
        glUseProgram(skyProg);
        glUniform2f(glGetUniformLocation(skyProg, "uRes"), float(winW), float(winH));
        glUniform3fv(glGetUniformLocation(skyProg, "uHorizon"), 1, glm::value_ptr(FOG_COLOR));
        glUniform3f(glGetUniformLocation(skyProg, "uZenith"), 0.20f, 0.42f, 0.76f);
        glUniform1f(glGetUniformLocation(skyProg, "uTime"), float(now));
        glBindVertexArray(emptyVAO);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glEnable(GL_DEPTH_TEST);

        // ---- Main world pass ----
        glUseProgram(worldProg);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, textures.texture());
        glUniform1i(uBlocks, 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, shadowTex);
        glUniform1i(uShadowMap, 1);
        glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vp));
        glUniformMatrix4fv(uLightVP, 1, GL_FALSE, glm::value_ptr(lightVP));
        glUniform3fv(uCamPos, 1, glm::value_ptr(eye));
        glUniform3fv(uFogColor, 1, glm::value_ptr(FOG_COLOR));
        glUniform1f(uFogStart, FOG_START);
        glUniform1f(uFogEnd, FOG_END);
        glUniform3fv(uSunDir, 1, glm::value_ptr(SUN_DIR));

        for (auto& [key, m] : visible) {
            glBindVertexArray(m->vao);
            glDrawArrays(GL_TRIANGLES, 0, m->count);
        }
        if (playerCount) {
            glBindVertexArray(playerVAO);
            glDrawArrays(GL_TRIANGLES, 0, playerCount);
        }

        // ---- Animated ocean / sea channel ----
        glUseProgram(waterProg);
        glUniformMatrix4fv(glGetUniformLocation(waterProg, "uVP"), 1, GL_FALSE,
                           glm::value_ptr(vp));
        glUniform3fv(glGetUniformLocation(waterProg, "uCamPos"), 1, glm::value_ptr(eye));
        glUniform3fv(glGetUniformLocation(waterProg, "uFogColor"), 1, glm::value_ptr(FOG_COLOR));
        glUniform3fv(glGetUniformLocation(waterProg, "uSunDir"), 1, glm::value_ptr(SUN_DIR));
        glUniform1f(glGetUniformLocation(waterProg, "uTime"), float(now));
        glUniform1f(glGetUniformLocation(waterProg, "uFogStart"), FOG_START);
        glUniform1f(glGetUniformLocation(waterProg, "uFogEnd"), FOG_END);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
        glBindVertexArray(waterVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);

        // ---- Smooth weapon viewmodel ----
        if (playing && myAlive) {
            auto vm = buildSmoothViewModel(recoil);
            glClear(GL_DEPTH_BUFFER_BIT);
            glm::mat4 vmVP = glm::perspective(glm::radians(65.0f),
                                             float(winW) / float(winH), 0.01f, 10.0f);
            glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vmVP));
            glUniform3f(uCamPos, 0, 0, 0);
            bindVertexLayout(weaponVAO, weaponVBO, vm, GL_DYNAMIC_DRAW);
            glBindVertexArray(weaponVAO);
            glDrawArrays(GL_TRIANGLES, 0, GLsizei(vm.size()));
        }

        // ---- UI (unchanged) ----
        ui.begin(winW, winH);
        if (screen == Screen::PLAYING && myId != 0) {
            if (now < damageFlashUntil)
                ui.rect(0, 0, float(winW), float(winH), {0.8f, 0, 0, 0.18f});
            ui.rect(20, 20, 230, 74, PANEL);
            ui.rect(20, 20, 4, 74, ACCENT);
            ui.text("AKILL // ARENA 01", 34, 28, 18, WHITE);
            ui.text("PLAYERS  " + std::to_string(remotes.size() + 1), 34, 54, 15, MUTED);
            ui.text("FPS  " + std::to_string(int(fps)), 160, 54, 15, MUTED);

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

            // Erangel minimap
            float mmS = 176.0f, mmX = winW - mmS - 20.0f, mmY = winH - mmS - 110.0f;
            ui.rect(mmX - 4, mmY - 4, mmS + 8, mmS + 8, PANEL);
            ui.image(minimapTex, mmX, mmY, mmS, mmS);
            ui.outline(mmX, mmY, mmS, mmS, 1.0f, {0.55f,0.60f,0.68f,0.85f});
            for (const auto& p : world.pois()) {
                float ppx = mmX + p.x / WORLD_SIZE * mmS;
                float ppy = mmY + p.z / WORLD_SIZE * mmS;
                ui.rect(ppx - 1.5f, ppy - 1.5f, 3, 3, ACCENT);
                if (std::hypot(p.x - local.pos.x, p.z - local.pos.z) < 260.0f)
                    ui.text(p.name, ppx, ppy + 4, 9, WHITE, 1);
            }
            float mpx = mmX + local.pos.x / WORLD_SIZE * mmS;
            float mpy = mmY + local.pos.z / WORLD_SIZE * mmS;
            ui.rect(mpx - 3, mpy - 3, 6, 6, {1.0f, 0.25f, 0.15f, 1.0f});
            ui.rect(mpx - 1, mpy - 1, 2, 2, WHITE);

            ui.rect(20, winH - 96, 240, 76, PANEL);
            ui.rect(20, winH - 96, 4, 76, ACCENT);
            ui.text("HEALTH", 34, winH - 90, 14, MUTED);
            ui.text(std::to_string(myHealth), 214, winH - 94, 30, WHITE, 2);
            ui.rect(34, winH - 52, 212, 16, {0.10f,0.12f,0.14f,0.9f});
            float hpFrac = float(myHealth) / float(MAX_HEALTH);
            ui.rect(34, winH - 52, 212 * hpFrac, 16,
                    hpFrac < 0.35f ? glm::vec4(0.95f,0.20f,0.20f,1)
                                   : glm::vec4(0.25f,0.85f,0.35f,1));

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

            if (!myAlive) {
                ui.rect(0, 0, float(winW), float(winH), {0.55f, 0, 0, 0.28f});
                ui.rect(cx - 190, cy - 60, 380, 110, PANEL);
                ui.rect(cx - 190, cy - 60, 380, 4, ACCENT);
                ui.text("ELIMINATED", cx, cy - 40, 38, WHITE, 1);
                ui.text("RESPAWNING...", cx, cy + 12, 18, MUTED, 1);
            }
        }

        if (screen == Screen::MENU) {
            ui.rect(0, 0, float(winW), float(winH), {0.02f, 0.03f, 0.05f, 0.72f});
            ui.rect(cx - 260, cy - 180, 520, 380, {0.03f, 0.04f, 0.07f, 0.92f});
            ui.rect(cx - 260, cy - 180, 520, 6, ACCENT);
            ui.text("AKILL", cx, cy - 150, 76, WHITE, 1);
            ui.text("ERANGEL ISLAND  //  BATTLE ROYALE", cx, cy - 58, 16, ACCENT, 1);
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
