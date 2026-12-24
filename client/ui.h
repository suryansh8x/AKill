#pragma once

#include <GL/glew.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <glm/glm.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace akill {
namespace ui {

struct Glyph {
    float u0 = 0, v0 = 0, u1 = 0, v1 = 0;
    float advance = 0;
    float w = 0, h = 0, top = 0;
};

// Bakes ASCII 32..126 into a single grayscale OpenGL texture via FreeType.
class FontAtlas {
public:
    bool load(const char* path, int pixelSize = 32) {
        FT_Library lib = nullptr;
        if (FT_Init_FreeType(&lib) != 0) {
            std::fprintf(stderr, "FT_Init_FreeType failed\n");
            return false;
        }
        FT_Face face = nullptr;
        if (FT_New_Face(lib, path, 0, &face) != 0) {
            std::fprintf(stderr, "FT_New_Face failed: %s\n", path);
            FT_Done_FreeType(lib);
            return false;
        }
        FT_Set_Pixel_Sizes(face, 0, pixelSize);
        pixelSize_ = float(pixelSize);
        ascender_ = float(face->size->metrics.ascender) / 64.0f;
        lineHeight_ = float(face->size->metrics.height) / 64.0f;

        constexpr int AW = 1024, AH = 1024;
        std::vector<uint8_t> atlas(size_t(AW) * AH, 0);
        int penX = 2, penY = 2, rowH = 0;

        for (int c = 32; c < 127; ++c) {
            if (FT_Load_Char(face, c, FT_LOAD_RENDER) != 0) continue;
            FT_Bitmap& bm = face->glyph->bitmap;
            int bw = int(bm.width), bh = int(bm.rows);
            if (penX + bw + 2 >= AW) {
                penX = 2;
                penY += rowH + 2;
                rowH = 0;
            }
            if (penY + bh + 2 >= AH) break;

            int pitch = bm.pitch;
            for (int y = 0; y < bh; ++y) {
                const uint8_t* src = pitch >= 0
                                     ? bm.buffer + y * size_t(pitch)
                                     : bm.buffer + size_t(bh - 1 - y) * size_t(-pitch);
                uint8_t* dst = atlas.data() + size_t(penY + y) * AW + penX;
                std::memcpy(dst, src, size_t(std::min(bw, std::abs(pitch))));
            }

            Glyph& g = glyphs_[c];
            g.u0 = float(penX) / AW;
            g.v0 = float(penY) / AH;
            g.u1 = float(penX + bw) / AW;
            g.v1 = float(penY + bh) / AH;
            g.w = float(bw);
            g.h = float(bh);
            g.top = float(face->glyph->bitmap_top);
            g.advance = float(face->glyph->advance.x) / 64.0f;

            penX += bw + 2;
            rowH = std::max(rowH, bh);
        }

        FT_Done_Face(face);
        FT_Done_FreeType(lib);

        glGenTextures(1, &tex_);
        glBindTexture(GL_TEXTURE_2D, tex_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, AW, AH, 0, GL_RED,
                     GL_UNSIGNED_BYTE, atlas.data());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return true;
    }

    const Glyph& glyph(char c) const {
        unsigned char uc = static_cast<unsigned char>(c);
        return glyphs_[uc < 128 ? uc : '?'];
    }
    float pixelSize() const { return pixelSize_; }
    float ascender() const { return ascender_; }
    float lineHeight() const { return lineHeight_; }
    GLuint texture() const { return tex_; }

    float measure(const std::string& s, float size) const {
        float scale = size / pixelSize_;
        float w = 0.0f;
        for (char c : s) w += glyph(c).advance * scale;
        return w;
    }

private:
    GLuint tex_ = 0;
    float pixelSize_ = 32, ascender_ = 30, lineHeight_ = 38;
    Glyph glyphs_[128]{};
};

struct UIVertex {
    float x, y, u, v, r, g, b, a, tex;
};

// Single-batch 2D renderer: solid rects + antialiased text in one draw call.
class Renderer {
public:
    bool init(const char* fontPath, int fontPx = 32) {
        if (!font_.load(fontPath, fontPx)) return false;
        const char* vs = R"(
#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec4 aColor;
layout(location=3) in float aTex;
out vec2 vUV;
out vec4 vColor;
out float vTex;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vUV = aUV; vColor = aColor; vTex = aTex;
})";
        const char* fs = R"(
#version 330 core
uniform sampler2D uAtlas;
uniform sampler2D uOverlay;
in vec2 vUV;
in vec4 vColor;
in float vTex;
out vec4 outColor;
void main() {
    if (vTex > 1.5) outColor = texture(uOverlay, vUV) * vColor;
    else outColor = vec4(vColor.rgb, vColor.a * (vTex > 0.5 ? texture(uAtlas, vUV).r : 1.0));
})";
        prog_ = link(vs, fs);
        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        constexpr GLsizei S = sizeof(UIVertex);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, S, (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, S, (void*)(2 * sizeof(float)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, S, (void*)(4 * sizeof(float)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, S, (void*)(8 * sizeof(float)));
        glBindVertexArray(0);
        return true;
    }

    void begin(int w, int h) {
        w_ = w;
        h_ = h;
        verts_.clear();
    }

    void rect(float x, float y, float rw, float rh, const glm::vec4& c) {
        if (rw <= 0 || rh <= 0) return;
        quad(x, y, rw, rh, 0, 0, 0, 0, c, 0.0f);
    }

    void outline(float x, float y, float rw, float rh, float t, const glm::vec4& c) {
        rect(x, y, rw, t, c);
        rect(x, y + rh - t, rw, t, c);
        rect(x, y, t, rh, c);
        rect(x + rw - t, y, t, rh, c);
    }

    // Textured RGBA quad (minimap / image overlay).
    void image(GLuint tex, float x, float y, float rw, float rh) {
        overlay_ = tex;
        quad(x, y, rw, rh, 0, 0, 1, 1, {1,1,1,1}, 2.0f);
    }

    // align: 0 = left, 1 = center, 2 = right. Coordinates from top-left.
    void text(const std::string& s, float x, float y, float size,
              const glm::vec4& c, int align = 0) {
        float scale = size / font_.pixelSize();
        if (align == 1) x -= font_.measure(s, size) * 0.5f;
        else if (align == 2) x -= font_.measure(s, size);
        float baseline = y + font_.ascender() * scale;
        for (char ch : s) {
            const Glyph& g = font_.glyph(ch);
            if (g.w > 0 && g.h > 0)
                quad(x, baseline - g.top * scale, g.w * scale, g.h * scale,
                     g.u0, g.v0, g.u1, g.v1, c, 1.0f);
            x += g.advance * scale;
        }
    }

    float measure(const std::string& s, float size) const {
        return font_.measure(s, size);
    }

    void render() {
        if (verts_.empty()) return;
        bool depthWas = glIsEnabled(GL_DEPTH_TEST);
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        glUseProgram(prog_);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, font_.texture());
        glUniform1i(glGetUniformLocation(prog_, "uAtlas"), 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, overlay_ ? overlay_ : font_.texture());
        glUniform1i(glGetUniformLocation(prog_, "uOverlay"), 1);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts_.size() * sizeof(UIVertex)),
                     verts_.data(), GL_DYNAMIC_DRAW);
        glBindVertexArray(vao_);
        glDrawArrays(GL_TRIANGLES, 0, GLsizei(verts_.size()));
        glBindVertexArray(0);

        glDisable(GL_BLEND);
        if (depthWas) glEnable(GL_DEPTH_TEST);
    }

private:
    static GLuint compile(GLenum type, const char* src) {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[512];
            glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            std::fprintf(stderr, "UI shader error: %s\n", log);
            std::abort();
        }
        return s;
    }
    static GLuint link(const char* vs, const char* fs) {
        GLuint p = glCreateProgram();
        GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
        glAttachShader(p, v); glAttachShader(p, f);
        glLinkProgram(p);
        GLint ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[512];
            glGetProgramInfoLog(p, sizeof(log), nullptr, log);
            std::fprintf(stderr, "UI link error: %s\n", log);
            std::abort();
        }
        glDeleteShader(v); glDeleteShader(f);
        return p;
    }

    void quad(float x, float y, float rw, float rh,
              float u0, float v0, float u1, float v1,
              const glm::vec4& c, float tex) {
        float x0 = x / (w_ * 0.5f) - 1.0f, x1 = (x + rw) / (w_ * 0.5f) - 1.0f;
        float y0 = 1.0f - y / (h_ * 0.5f), y1 = 1.0f - (y + rh) / (h_ * 0.5f);
        auto v = [&](float px, float py, float pu, float pv) {
            verts_.push_back({px, py, pu, pv, c.r, c.g, c.b, c.a, tex});
        };
        v(x0, y0, u0, v0); v(x1, y0, u1, v0); v(x1, y1, u1, v1);
        v(x0, y0, u0, v0); v(x1, y1, u1, v1); v(x0, y1, u0, v1);
    }

    GLuint prog_ = 0, vao_ = 0, vbo_ = 0, overlay_ = 0;
    FontAtlas font_;
    int w_ = 1, h_ = 1;
    std::vector<UIVertex> verts_;
};

} // namespace ui
} // namespace akill
