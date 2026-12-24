#include "world.h"
#include <cstdint>
#include <sys/types.h>
#include <algorithm>
#include <cmath>

namespace akill {
    namespace {
        constexpr float EPS = 1e-4f;

        float hash2(int x, int z, uint32_t seed) {
            uint32_t h = uint32_t(x) * 374761393u + uint32_t(z) * 668265263u + seed * 1274126177u;
            h = (h ^ (h >> 13)) * 1274126177u;
            h ^= (h >> 16);
            return float(h) / 4294967295.0f;
        }

        float smooth(float t) { return t * t * (3.0f - 2.0f * t); }

        float noise(float x, float z, uint32_t seed) {
            int ix = int(std::floor(x)), iz = int(std::floor(z));
            float fx = smooth(x - ix), fz = smooth(z - iz);
            float a = hash2(ix,     iz,     seed);
            float b = hash2(ix + 1, iz,     seed);
            float c = hash2(ix,     iz + 1, seed);
            float d = hash2(ix + 1, iz + 1, seed);
            return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz;
        }

        float fbm(float x, float z, uint32_t seed) {
            float sum = 0, amp = 0.5f, freq = 1.0f, norm = 0;
            for (int i = 0; i < 4; ++i) {
                sum += noise(x * freq, z * freq, seed + i * 97) * amp;
                norm += amp;
                amp *= 0.5f;
                freq *= 2.0f;
            }
            return sum / norm;
        }
    }

    bool World::inBounds(int x, int y, int z) const {
        return x >= 0 && x < WORLD_SIZE && z >= 0 && z < WORLD_SIZE &&
               y >= 0 && y < WORLD_HEIGHT;
    }

    Block World::get(int x, int y, int z) const {
        if (!inBounds(x, y, z)) return AIR;
        return Block(blocks_[index(x, y, z)]);
    }

    bool World::solid(int x, int y, int z) const {
        if (y < 0) return true; // floor of the world
        return get(x, y, z) != AIR;
    }

    int World::groundHeight(int x, int z) const {
        for (int y = WORLD_HEIGHT - 1; y >= 0; --y) {
            if (get(x, y, z) != AIR) return y;
        }
        return -1;
    }

    AABB World::makeBox(const glm::vec3& pos, float radius, float height) const {
        float halfH = height * 0.5f;
        return {pos - glm::vec3(radius, halfH, radius),
                pos + glm::vec3(radius, halfH, radius)};
    }

    bool World::collides(const AABB& box) const {
        int x0 = int(std::floor(box.min.x + EPS));
        int x1 = int(std::floor(box.max.x - EPS));
        int y0 = int(std::floor(box.min.y + EPS));
        int y1 = int(std::floor(box.max.y - EPS));
        int z0 = int(std::floor(box.min.z + EPS));
        int z1 = int(std::floor(box.max.z - EPS));
        for (int y = y0; y <= y1; ++y)
            for (int z = z0; z <= z1; ++z)
                for (int x = x0; x <= x1; ++x)
                    if (solid(x, y, z)) return true;
        return false;
    }

    void World::moveBody(glm::vec3& pos, const glm::vec3& delta,
                         float radius, float height, bool& onGround) const {
        AABB box = makeBox(pos, radius, height);
        onGround = false;

        float maxDelta = std::max({std::abs(delta.x), std::abs(delta.y), std::abs(delta.z)});
        int steps = std::max(1, int(std::ceil(maxDelta / 0.25f)));
        glm::vec3 step = delta / float(steps);

        for (int s = 0; s < steps; ++s) {
            // --- X axis ---
            box.min.x += step.x;
            box.max.x += step.x;
            if (collides(box)) {
                if (step.x > 0) {
                    float face = std::floor(box.max.x + EPS) - 2 * radius;
                    box.max.x = face + 2 * radius;
                    box.min.x = face;
                } else if (step.x < 0) {
                    float face = std::floor(box.min.x - EPS) + 1.0f;
                    box.min.x = face;
                    box.max.x = face + 2 * radius;
                }
                if (collides(box)) { box.min.x -= step.x; box.max.x -= step.x; }
                step.x = 0;
            }

            // --- Z axis ---
            box.min.z += step.z;
            box.max.z += step.z;
            if (collides(box)) {
                if (step.z > 0) {
                    float face = std::floor(box.max.z + EPS) - 2 * radius;
                    box.max.z = face + 2 * radius;
                    box.min.z = face;
                } else if (step.z < 0) {
                    float face = std::floor(box.min.z - EPS) + 1.0f;
                    box.min.z = face;
                    box.max.z = face + 2 * radius;
                }
                if (collides(box)) { box.min.z -= step.z; box.max.z -= step.z; }
                step.z = 0;
            }

            // --- Y axis ---
            box.min.y += step.y;
            box.max.y += step.y;
            if (collides(box)) {
                if (step.y < 0) {
                    float top = std::floor(box.min.y - EPS) + 1.0f;
                    box.min.y = top;
                    box.max.y = top + height;
                    onGround = true;
                } else if (step.y > 0) {
                    float bottom = std::floor(box.max.y + EPS);
                    box.max.y = bottom;
                    box.min.y = bottom - height;
                }
                if (collides(box)) {
                    box.min.y -= step.y;
                    box.max.y -= step.y;
                    if (step.y < 0) onGround = true;
                }
                step.y = 0;
            }
        }

        pos = (box.min + box.max) * 0.5f;
    }

    float World::raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist) const {
        // Simple fixed-step ray march; 0.05m resolution is plenty for 1m blocks.
        constexpr float STEP = 0.05f;
        for (float t = 0.0f; t <= maxDist; t += STEP) {
            glm::vec3 p = origin + dir * t;
            if (solid(int(std::floor(p.x)), int(std::floor(p.y)), int(std::floor(p.z))))
                return t;
        }
        return maxDist;
    }

    glm::vec3 World::blockColor(Block b, int face) {
        // Simple directional shading baked into vertex colors (no lighting pass needed).
        static constexpr float shade[6] = {0.78f, 0.72f, 1.00f, 0.45f, 0.88f, 0.68f};
        glm::vec3 base(1.0f);
        switch (b) {
            case GRASS:    base = (face == 2) ? glm::vec3(0.34f, 0.62f, 0.28f)
                                              : glm::vec3(0.42f, 0.35f, 0.24f); break;
            case DIRT:     base = glm::vec3(0.42f, 0.32f, 0.22f); break;
            case STONE:    base = glm::vec3(0.48f, 0.49f, 0.52f); break;
            case CONCRETE: base = glm::vec3(0.72f, 0.72f, 0.70f); break;
            case WOOD:     base = glm::vec3(0.62f, 0.44f, 0.24f); break;
            default:       base = glm::vec3(1.0f); break;
        }
        return base * shade[face];
    }

    void World::generate(uint32_t seed) {
        blocks_.assign(size_t(WORLD_SIZE) * WORLD_SIZE * WORLD_HEIGHT, uint8_t(AIR));

        // 1. Rolling terrain from layered value noise.
        for (int z = 0; z < WORLD_SIZE; ++z) {
            for (int x = 0; x < WORLD_SIZE; ++x) {
                float h = 5.0f + fbm(x / 48.0f, z / 48.0f, seed) * 12.0f;
                int top = std::clamp(int(h), 2, WORLD_HEIGHT - 12);
                for (int y = 0; y <= top; ++y) {
                    Block b = (y == top) ? GRASS : (y >= top - 3 ? DIRT : STONE);
                    blocks_[index(x, y, z)] = uint8_t(b);
                }
            }
        }

        // 2. Blocky concrete compounds (cover + PUBG-style sightlines).
        struct Building { int x, z, w, d, h; };
        const Building buildings[] = {
            {60,  60,  10, 8,  5}, {140, 90,  8,  12, 6}, {230, 180, 12, 10, 5},
            {330, 300, 9,  9,  6}, {420, 150, 10, 8,  5}, {90,  380, 12, 10, 6},
            {260, 420, 8,  8,  5}, {400, 420, 10, 12, 6}, {180, 250, 10, 10, 5},
        };
        for (const auto& b : buildings) {
            int padH = groundHeight(b.x + b.w / 2, b.z + b.d / 2);
            for (int z = b.z - 1; z <= b.z + b.d; ++z) {
                for (int x = b.x - 1; x <= b.x + b.w; ++x) {
                    if (!inBounds(x, 0, z)) continue;
                    for (int y = padH + 1; y < WORLD_HEIGHT; ++y)
                        blocks_[index(x, y, z)] = uint8_t(AIR);
                    for (int y = 0; y <= padH; ++y)
                        blocks_[index(x, y, z)] = uint8_t(y == padH ? CONCRETE : DIRT);
                }
            }
            int floorY = padH + 1;
            for (int y = floorY; y < floorY + b.h; ++y) {
                int localY = y - floorY;
                for (int z = b.z; z < b.z + b.d; ++z) {
                    for (int x = b.x; x < b.x + b.w; ++x) {
                        bool wall = (x == b.x || x == b.x + b.w - 1 ||
                                     z == b.z || z == b.z + b.d - 1);
                        if (!wall) continue;
                        bool door   = (z == b.z && x == b.x + b.w / 2 && localY < 3);
                        bool window = (localY == 2 && (x == b.x || x == b.x + b.w - 1) &&
                                       (z - b.z) % 3 == 1);
                        if (!door && !window) blocks_[index(x, y, z)] = uint8_t(CONCRETE);
                    }
                }
            }
            for (int z = b.z; z < b.z + b.d; ++z)
                for (int x = b.x; x < b.x + b.w; ++x)
                    blocks_[index(x, floorY + b.h - 1, z)] = uint8_t(CONCRETE);
        }

        // 3. Scattered 2x2x2 wooden crates for quick cover.
        for (int i = 0; i < 120; ++i) {
            int x = 8 + int(hash2(i, 1, seed) * (WORLD_SIZE - 16));
            int z = 8 + int(hash2(i, 2, seed) * (WORLD_SIZE - 16));
            int y = groundHeight(x, z) + 1;
            if (y < 0 || y + 2 >= WORLD_HEIGHT) continue;
            for (int dy = 0; dy < 2; ++dy)
                for (int dz = 0; dz < 2; ++dz)
                    for (int dx = 0; dx < 2; ++dx)
                        if (inBounds(x + dx, y + dy, z + dz))
                            blocks_[index(x + dx, y + dy, z + dz)] = uint8_t(WOOD);
        }
    }
}
