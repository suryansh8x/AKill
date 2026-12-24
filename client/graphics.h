#pragma once

#include <GL/glew.h>
#include <glm/glm.hpp>
#include <png.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <csetjmp>
#include <cstring>
#include <string>
#include <vector>

namespace akill {

// Smooth terrain / structure texture layers (256x256, upscaled Minecraft base + detail).
enum SmoothLayer : int {
    SMOOTH_GRASS = 0,
    SMOOTH_DIRT,
    SMOOTH_ROCK,
    SMOOTH_BRICK,
    SMOOTH_CONCRETE,
    SMOOTH_WOOD,
    SMOOTH_SAND,
    SMOOTH_ASPHALT,
    SMOOTH_LEAVES,
    SMOOTH_RED,
    SMOOTH_BLUE,
    SMOOTH_WHITE,
    SMOOTH_COUNT
};

constexpr int LAYER_TERRAIN = -2;  // fragment shader blends grass/dirt/rock by slope
constexpr int LAYER_FLAT    = -1;  // use vertex color

// Unified vertex layout shared by terrain, structures, players, and viewmodel.
struct Vertex {
    float x, y, z, nx, ny, nz, u, v, layer, r, g, b, shade;
};

// Builds mipmapped, anisotropically filtered 256x256 textures from the
// Minecraft 16x16 PNGs (bilinear upscale + tileable detail noise).
class SmoothTextures {
public:
    bool load(const char* dir) {
        static const char* names[SMOOTH_COUNT] = {
            "grass_block_top", "dirt", "cobblestone",
            "bricks", "light_gray_concrete", "oak_planks",
            "sand", "gray_concrete", "oak_leaves",
            "red_concrete", "blue_concrete", "white_concrete"
        };
        constexpr int SRC = 16, DST = 256;
        std::vector<uint8_t> data(size_t(DST) * DST * 4 * SMOOTH_COUNT, 0);

        for (int l = 0; l < SMOOTH_COUNT; ++l) {
            std::string path = std::string(dir) + "/" + names[l] + ".png";
            uint8_t src[SRC * SRC * 4];
            if (!readPNG(path, src, SRC, SRC)) return false;

            if (l == SMOOTH_GRASS) {
                for (int i = 0; i < SRC * SRC; ++i) {
                    src[i * 4 + 0] = uint8_t(src[i * 4 + 0] * 0.48f);
                    src[i * 4 + 1] = uint8_t(src[i * 4 + 1] * 0.75f);
                    src[i * 4 + 2] = uint8_t(src[i * 4 + 2] * 0.36f);
                }
            }

            uint8_t* dst = data.data() + size_t(l) * DST * DST * 4;
            for (int y = 0; y < DST; ++y) {
                float fy = float(y) / DST * SRC - 0.5f;
                int y0 = int(std::floor(fy)), y1 = y0 + 1;
                float ty = fy - y0;
                for (int x = 0; x < DST; ++x) {
                    float fx = float(x) / DST * SRC - 0.5f;
                    int x0 = int(std::floor(fx)), x1 = x0 + 1;
                    float tx = fx - x0;
                    auto px = [&](int xx, int yy, int c) -> float {
                        xx = (xx + SRC) % SRC;
                        yy = (yy + SRC) % SRC;
                        return float(src[(yy * SRC + xx) * 4 + c]);
                    };
                    float detail = tileNoise(float(x) / DST * 16.0f, float(y) / DST * 16.0f) - 0.5f;
                    float grain  = tileNoise(float(x) / DST * 64.0f, float(y) / DST * 64.0f) - 0.5f;
                    float mul = 1.0f + detail * 0.26f + grain * 0.10f;
                    for (int c = 0; c < 3; ++c) {
                        float v = (px(x0,y0,c)*(1-tx) + px(x1,y0,c)*tx)*(1-ty)
                                + (px(x0,y1,c)*(1-tx) + px(x1,y1,c)*tx)*ty;
                        dst[(y * DST + x) * 4 + c] = uint8_t(std::clamp(v * mul, 0.0f, 255.0f));
                    }
                    dst[(y * DST + x) * 4 + 3] = 255;
                }
            }
        }

        glGenTextures(1, &tex_);
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex_);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, DST, DST, SMOOTH_COUNT,
                     0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
        if (GLEW_EXT_texture_filter_anisotropic) {
            GLfloat maxAniso = 0;
            glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxAniso);
            glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                            std::min(maxAniso, 8.0f));
        }
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        return true;
    }

    GLuint texture() const { return tex_; }

private:
    static float hash(int x, int y) {
        uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= (h >> 16);
        return float(h) / 4294967295.0f;
    }
    // Tileable periodic value noise (period 32).
    static float tileNoise(float x, float y) {
        int ix = int(std::floor(x)), iy = int(std::floor(y));
        float fx = x - ix, fy = y - iy;
        fx = fx * fx * (3 - 2 * fx);
        fy = fy * fy * (3 - 2 * fy);
        auto h = [](int a, int b) { return hash((a % 32 + 32) % 32, (b % 32 + 32) % 32); };
        return (h(ix,iy)*(1-fx) + h(ix+1,iy)*fx)*(1-fy)
             + (h(ix,iy+1)*(1-fx) + h(ix+1,iy+1)*fx)*fy;
    }
    static bool readPNG(const std::string& path, uint8_t* out, int W, int H) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "Missing texture: %s\n", path.c_str()); return false; }
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png_create_info_struct(png);
        if (!png || !info) { png_destroy_read_struct(&png, &info, nullptr); std::fclose(f); return false; }
        if (setjmp(png_jmpbuf(png))) {
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(f);
            std::fprintf(stderr, "Corrupt PNG: %s\n", path.c_str());
            return false;
        }
        png_init_io(png, f);
        png_read_info(png, info);
        if (int(png_get_image_width(png, info)) != W ||
            int(png_get_image_height(png, info)) != H) {
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(f);
            return false;
        }
        png_set_expand(png);
        png_set_tRNS_to_alpha(png);
        png_set_strip_16(png);
        png_set_gray_to_rgb(png);
        png_set_strip_alpha(png);
        png_set_add_alpha(png, 255, PNG_FILLER_AFTER);
        png_read_update_info(png, info);
        std::vector<png_bytep> rows{size_t(H)};
        for (int y = 0; y < H; ++y) rows[size_t(y)] = out + size_t(y) * W * 4;
        png_read_image(png, rows.data());
        png_destroy_read_struct(&png, &info, nullptr);
        std::fclose(f);
        return true;
    }

    GLuint tex_ = 0;
};

// ---- Smooth procedural primitives (all LAYER_FLAT, smooth normals) ----
inline void pushVert(std::vector<Vertex>& v, const glm::vec3& p, const glm::vec3& n,
                     float u, float vv, int layer, const glm::vec3& col,
                     float shade = 1.0f) {
    v.push_back({p.x, p.y, p.z, n.x, n.y, n.z, u, vv, float(layer),
                 col.r, col.g, col.b, shade});
}

inline void addSmoothSphere(std::vector<Vertex>& v, const glm::vec3& center,
                            float radius, const glm::vec3& col,
                            int seg = 16, int rings = 10) {
    for (int r = 0; r < rings; ++r) {
        float t0 = 3.14159265f * float(r) / rings;
        float t1 = 3.14159265f * float(r + 1) / rings;
        for (int s = 0; s < seg; ++s) {
            float p0 = 6.2831853f * float(s) / seg;
            float p1 = 6.2831853f * float(s + 1) / seg;
            auto sph = [&](float t, float p) {
                glm::vec3 n(std::sin(t)*std::cos(p), std::cos(t), std::sin(t)*std::sin(p));
                return std::make_pair(center + n * radius, n);
            };
            auto a = sph(t0,p0), b = sph(t1,p0), c = sph(t1,p1), d = sph(t0,p1);
            pushVert(v,a.first,a.second,0,0,LAYER_FLAT,col);
            pushVert(v,b.first,b.second,0,1,LAYER_FLAT,col);
            pushVert(v,c.first,c.second,1,1,LAYER_FLAT,col);
            pushVert(v,a.first,a.second,0,0,LAYER_FLAT,col);
            pushVert(v,c.first,c.second,1,1,LAYER_FLAT,col);
            pushVert(v,d.first,d.second,1,0,LAYER_FLAT,col);
        }
    }
}

inline void addSmoothCylinder(std::vector<Vertex>& v, const glm::vec3& a,
                              const glm::vec3& b, float radA, float radB,
                              const glm::vec3& col, int seg = 14) {
    glm::vec3 axis = glm::normalize(b - a);
    glm::vec3 up = std::abs(axis.y) > 0.9f ? glm::vec3(1,0,0) : glm::vec3(0,1,0);
    glm::vec3 u = glm::normalize(glm::cross(up, axis));
    glm::vec3 w = glm::cross(axis, u);
    float slope = (radA - radB) / glm::length(b - a);
    for (int s = 0; s < seg; ++s) {
        float p0 = 6.2831853f * float(s) / seg;
        float p1 = 6.2831853f * float(s + 1) / seg;
        auto ring = [&](float p, const glm::vec3& o, float rad) {
            glm::vec3 dir = u * std::cos(p) + w * std::sin(p);
            glm::vec3 n = glm::normalize(dir + axis * slope);
            return std::make_pair(o + dir * rad, n);
        };
        auto q0 = ring(p0,a,radA), q1 = ring(p1,a,radA);
        auto q2 = ring(p1,b,radB), q3 = ring(p0,b,radB);
        pushVert(v,q0.first,q0.second,0,0,LAYER_FLAT,col);
        pushVert(v,q1.first,q1.second,1,0,LAYER_FLAT,col);
        pushVert(v,q2.first,q2.second,1,1,LAYER_FLAT,col);
        pushVert(v,q0.first,q0.second,0,0,LAYER_FLAT,col);
        pushVert(v,q2.first,q2.second,1,1,LAYER_FLAT,col);
        pushVert(v,q3.first,q3.second,0,1,LAYER_FLAT,col);
    }
}

inline void addSmoothCapsule(std::vector<Vertex>& v, const glm::vec3& base,
                             float radius, float cylinderHeight,
                             const glm::vec3& col) {
    addSmoothCylinder(v, base + glm::vec3(0,radius,0),
                      base + glm::vec3(0,radius + cylinderHeight,0),
                      radius, radius, col);
    addSmoothSphere(v, base + glm::vec3(0,radius,0), radius, col, 14, 6);
    addSmoothSphere(v, base + glm::vec3(0,radius + cylinderHeight,0), radius, col, 14, 6);
}

inline void addSmoothCone(std::vector<Vertex>& v, const glm::vec3& base,
                          float radius, float height, const glm::vec3& col, int seg = 12) {
    glm::vec3 apex = base + glm::vec3(0, height, 0);
    for (int s = 0; s < seg; ++s) {
        float p0 = 6.2831853f * float(s) / seg;
        float p1 = 6.2831853f * float(s + 1) / seg;
        glm::vec3 d0(std::cos(p0), 0, std::sin(p0));
        glm::vec3 d1(std::cos(p1), 0, std::sin(p1));
        glm::vec3 a = base + d0 * radius, b = base + d1 * radius;
        glm::vec3 n0 = glm::normalize(d0 * height + glm::vec3(0, radius, 0));
        glm::vec3 n1 = glm::normalize(d1 * height + glm::vec3(0, radius, 0));
        glm::vec3 na = glm::normalize(n0 + n1);
        pushVert(v,a,n0,0,0,LAYER_FLAT,col);
        pushVert(v,b,n1,1,0,LAYER_FLAT,col);
        pushVert(v,apex,na,0.5f,1,LAYER_FLAT,col);
    }
}

// Smooth-shaded stretched cube (rounded look via normal interpolation).
inline void addSmoothBox(std::vector<Vertex>& v, const glm::vec3& center,
                         const glm::vec3& half, const glm::vec3& col, float yaw = 0.0f) {
    float c = std::cos(yaw), s = std::sin(yaw);
    auto rot = [&](const glm::vec3& p) {
        return glm::vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    };
    static const int N[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    static const int C[6][4][3] = {
        {{1,0,0},{1,1,0},{1,1,1},{1,0,1}}, {{0,0,1},{0,1,1},{0,1,0},{0,0,0}},
        {{0,1,1},{1,1,1},{1,1,0},{0,1,0}}, {{0,0,0},{1,0,0},{1,0,1},{0,0,1}},
        {{1,0,1},{1,1,1},{0,1,1},{0,0,1}}, {{0,0,0},{0,1,0},{1,1,0},{1,0,0}},
    };
    for (int f = 0; f < 6; ++f) {
        glm::vec3 n(N[f][0],N[f][1],N[f][2]);
        auto corner = [&](int i) {
            const int* k = C[f][i];
            return center + rot(half * glm::vec3(float(k[0]*2-1), float(k[1]*2-1), float(k[2]*2-1)));
        };
        glm::vec3 p0=corner(0), p1=corner(1), p2=corner(2), p3=corner(3);
        glm::vec3 rn = rot(n);
        pushVert(v,p0,rn,0,0,LAYER_FLAT,col); pushVert(v,p1,rn,1,0,LAYER_FLAT,col); pushVert(v,p2,rn,1,1,LAYER_FLAT,col);
        pushVert(v,p0,rn,0,0,LAYER_FLAT,col); pushVert(v,p2,rn,1,1,LAYER_FLAT,col); pushVert(v,p3,rn,0,1,LAYER_FLAT,col);
    }
}

} // namespace akill
