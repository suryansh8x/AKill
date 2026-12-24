#include "world.h"

#include <SDL2/SDL.h>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>

using namespace akill;

namespace {

constexpr int   WINDOW_W      = 1280;
constexpr int   WINDOW_H      = 720;
constexpr float FIXED_DT      = 1.0f / 60.0f;
constexpr int   RENDER_CHUNKS = 12;   // 12 chunks = 192m draw radius
constexpr float FOG_START     = 90.0f;
constexpr float FOG_END       = 185.0f;
constexpr float PLAYER_RADIUS = 0.35f;
constexpr float PLAYER_HEIGHT = 1.8f;

const glm::vec3 FOG_COLOR(0.55f, 0.72f, 0.90f);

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
struct ChunkMesh { GLuint vao = 0, vbo = 0; GLsizei count = 0; bool dirty = true; };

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

// Cheap vertex ambient occlusion: darken corners touching neighboring blocks.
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

} // namespace

int main() {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS) != 0) {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("AKill - Milestone 1",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, WINDOW_W, WINDOW_H,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) { std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError()); return 1; }
    SDL_GLContext gl = SDL_GL_CreateContext(win);
    if (!gl) { std::fprintf(stderr, "SDL_GL_CreateContext: %s\n", SDL_GetError()); return 1; }
    SDL_GL_SetSwapInterval(1);

    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { std::fprintf(stderr, "glewInit failed\n"); return 1; }
    glGetError(); // clear harmless GLEW enum error on core profile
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
void main() { gl_Position = vec4(aPos, 0.0, 1.0); })", R"(
#version 330 core
out vec4 outColor;
void main() { outColor = vec4(1.0, 1.0, 1.0, 0.9); })");

    GLuint crossVAO = 0, crossVBO = 0;
    glGenVertexArrays(1, &crossVAO);
    glGenBuffers(1, &crossVBO);
    glBindVertexArray(crossVAO);
    glBindBuffer(GL_ARRAY_BUFFER, crossVBO);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindVertexArray(0);

    auto updateCrosshair = [&](int w, int h) {
        float gx = 6.0f / (w * 0.5f), gy = 6.0f / (h * 0.5f);
        float lx = 14.0f / (w * 0.5f), ly = 14.0f / (h * 0.5f);
        float v[16] = {
            -gx-lx,0, -gx,0,   gx,0, gx+lx,0,
            0,-gy-ly, 0,-gy,  0,gy, 0,gy+ly
        };
        glBindBuffer(GL_ARRAY_BUFFER, crossVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(v), v, GL_DYNAMIC_DRAW);
    };
    int winW = WINDOW_W, winH = WINDOW_H;
    updateCrosshair(winW, winH);

    std::printf("Generating world...\n");
    World world;
    world.generate(1337);

    glm::vec3 pos(24.0f, 0.0f, 24.0f);
    pos.y = float(world.groundHeight(24, 24)) + 1.0f + PLAYER_HEIGHT * 0.5f;
    glm::vec3 vel(0.0f);
    float yaw = 0.0f, pitch = 0.0f;
    bool onGround = false;

    std::unordered_map<uint64_t, ChunkMesh> chunks;
    auto key = [](int cx, int cz) -> uint64_t { return (uint64_t(cz) << 32) | uint32_t(cx); };

    glEnable(GL_DEPTH_TEST);
    glClearColor(FOG_COLOR.r, FOG_COLOR.g, FOG_COLOR.b, 1.0f);

    bool running = true;
    Uint64 last = SDL_GetPerformanceCounter();
    double accum = 0.0;
    double fpsTimer = 0.0;
    int fpsFrames = 0;

    while (running) {
        Uint64 now = SDL_GetPerformanceCounter();
        double dt = double(now - last) / double(SDL_GetPerformanceFrequency());
        last = now;
        dt = std::min(dt, 0.1);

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
                winW = ev.window.data1;
                winH = ev.window.data2;
                glViewport(0, 0, winW, winH);
                updateCrosshair(winW, winH);
            }
        }

        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        accum += dt;
        while (accum >= FIXED_DT) {
            glm::vec3 forward(std::sin(yaw), 0.0f, -std::cos(yaw));
            glm::vec3 right(std::cos(yaw), 0.0f, std::sin(yaw));
            glm::vec3 wish(0.0f);
            if (keys[SDL_SCANCODE_W]) wish += forward;
            if (keys[SDL_SCANCODE_S]) wish -= forward;
            if (keys[SDL_SCANCODE_D]) wish += right;
            if (keys[SDL_SCANCODE_A]) wish -= right;
            if (glm::length(wish) > 0.0f) wish = glm::normalize(wish);

            bool crouch = keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_C];
            bool sprint = keys[SDL_SCANCODE_LSHIFT] && !crouch;
            float speed = crouch ? 2.2f : (sprint ? 6.5f : 4.5f);
            float accel = onGround ? 40.0f : 8.0f;
            float blend = std::min(1.0f, accel * FIXED_DT);
            vel.x += (wish.x * speed - vel.x) * blend;
            vel.z += (wish.z * speed - vel.z) * blend;

            if (keys[SDL_SCANCODE_SPACE] && onGround) {
                vel.y = 7.2f;
                onGround = false;
            }
            vel.y -= 22.0f * FIXED_DT;
            vel.y = std::max(vel.y, -40.0f);

            world.moveBody(pos, vel * FIXED_DT, PLAYER_RADIUS, PLAYER_HEIGHT, onGround);
            if (onGround && vel.y < 0.0f) vel.y = 0.0f;
            accum -= FIXED_DT;
        }

        float eyeOffset = (keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_C]) ? 0.25f : 0.7f;
        glm::vec3 eye = pos + glm::vec3(0.0f, eyeOffset, 0.0f);
        glm::vec3 look(std::cos(pitch)*std::sin(yaw), std::sin(pitch),
                       -std::cos(pitch)*std::cos(yaw));
        glm::mat4 view = glm::lookAt(eye, eye + look, glm::vec3(0, 1, 0));
        glm::mat4 proj = glm::perspective(glm::radians(75.0f),
                                         float(winW) / float(winH), 0.05f, 240.0f);
        glm::mat4 vp = proj * view;
        auto planes = frustumPlanes(vp);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(worldProg);
        glUniformMatrix4fv(uVP, 1, GL_FALSE, glm::value_ptr(vp));
        glUniform3fv(uCamPos, 1, glm::value_ptr(eye));
        glUniform3fv(uFogColor, 1, glm::value_ptr(FOG_COLOR));
        glUniform1f(uFogStart, FOG_START);
        glUniform1f(uFogEnd, FOG_END);

        int pcx = int(std::floor(pos.x / CHUNK_SIZE));
        int pcz = int(std::floor(pos.z / CHUNK_SIZE));
        for (int dz = -RENDER_CHUNKS; dz <= RENDER_CHUNKS; ++dz) {
            for (int dx = -RENDER_CHUNKS; dx <= RENDER_CHUNKS; ++dx) {
                int cx = pcx + dx, cz = pcz + dz;
                if (cx < 0 || cx >= WORLD_CHUNKS || cz < 0 || cz >= WORLD_CHUNKS) continue;
                glm::vec3 mn(float(cx * CHUNK_SIZE), 0.0f, float(cz * CHUNK_SIZE));
                glm::vec3 mx = mn + glm::vec3(float(CHUNK_SIZE), float(WORLD_HEIGHT), float(CHUNK_SIZE));
                if (!boxVisible(planes, mn, mx)) continue;
                ChunkMesh& m = chunks[key(cx, cz)];
                if (m.dirty) buildChunk(world, cx, cz, m);
                if (m.count) {
                    glBindVertexArray(m.vao);
                    glDrawArrays(GL_TRIANGLES, 0, m.count);
                }
            }
        }

        glUseProgram(uiProg);
        glBindVertexArray(crossVAO);
        glDrawArrays(GL_LINES, 0, 8);
        glBindVertexArray(0);

        SDL_GL_SwapWindow(win);

        fpsTimer += dt;
        ++fpsFrames;
        if (fpsTimer >= 1.0) {
            std::printf("FPS: %d  pos: (%.1f, %.1f, %.1f)  ground: %d\n",
                        fpsFrames, pos.x, pos.y, pos.z, int(onGround));
            fpsTimer = 0.0;
            fpsFrames = 0;
        }
    }

    SDL_GL_DeleteContext(gl);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
