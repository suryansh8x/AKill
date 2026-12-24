#pragma once

#include <GL/glew.h>
#include <png.h>

#include <cstdio>
#include <csetjmp>
#include <string>
#include <vector>

namespace akill {

enum TexLayer : int {
    TEX_GRASS_TOP = 0,
    TEX_GRASS_SIDE,
    TEX_DIRT,
    TEX_STONE,
    TEX_COBBLE,
    TEX_BRICKS,
    TEX_CONCRETE,
    TEX_PLANKS,
    TEX_LOG,
    TEX_COUNT
};

// Loads 16x16 Minecraft block PNGs into a GL_TEXTURE_2D_ARRAY.
class BlockTextures {
public:
    bool load(const char* dir) {
        static const char* names[TEX_COUNT] = {
            "grass_block_top", "grass_block_side", "dirt", "stone",
            "cobblestone", "bricks", "light_gray_concrete", "oak_planks", "oak_log"
        };
        constexpr int W = 16, H = 16;
        std::vector<uint8_t> data(size_t(W) * H * 4 * TEX_COUNT, 0);
        for (int l = 0; l < TEX_COUNT; ++l) {
            std::string path = std::string(dir) + "/" + names[l] + ".png";
            uint8_t* layer = data.data() + size_t(l) * W * H * 4;
            if (!readPNG(path, layer, W, H))
                return false;
            // Modern Minecraft stores grass_top as grayscale and applies a biome tint.
            if (l == TEX_GRASS_TOP) {
                for (int i = 0; i < W * H; ++i) {
                    layer[i * 4 + 0] = uint8_t(layer[i * 4 + 0] * 0.48f);
                    layer[i * 4 + 1] = uint8_t(layer[i * 4 + 1] * 0.75f);
                    layer[i * 4 + 2] = uint8_t(layer[i * 4 + 2] * 0.36f);
                }
            }
        }
        glGenTextures(1, &tex_);
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex_);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, W, H, TEX_COUNT,
                     0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        return true;
    }

    GLuint texture() const { return tex_; }

private:
    static bool readPNG(const std::string& path, uint8_t* out, int W, int H) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "Missing texture: %s\n", path.c_str());
            return false;
        }
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png_create_info_struct(png);
        if (!png || !info) {
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(f);
            return false;
        }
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
            std::fprintf(stderr, "Unexpected texture size: %s\n", path.c_str());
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

} // namespace akill
