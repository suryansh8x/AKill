#include "world.h"

#include <algorithm>
#include <cmath>
#include <cstring>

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
    float a = hash2(ix, iz, seed), b = hash2(ix + 1, iz, seed);
    float c = hash2(ix, iz + 1, seed), d = hash2(ix + 1, iz + 1, seed);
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

} // namespace

bool World::inBounds(int x, int y, int z) const {
    return x >= 0 && x < WORLD_SIZE && z >= 0 && z < WORLD_SIZE &&
           y >= 0 && y < WORLD_HEIGHT;
}

void World::set(int x, int y, int z, Block b) {
    if (inBounds(x, y, z)) blocks_[index(x, y, z)] = uint8_t(b);
}

Block World::get(int x, int y, int z) const {
    if (!inBounds(x, y, z)) return AIR;
    return Block(blocks_[index(x, y, z)]);
}

bool World::solid(int x, int y, int z) const {
    if (y < 0) return true;
    Block b = get(x, y, z);
    return b != AIR && b != WATER;
}

int World::groundHeight(int x, int z) const {
    if (x < 0 || x >= WORLD_SIZE || z < 0 || z >= WORLD_SIZE) return -1;
    for (int y = WORLD_HEIGHT - 1; y >= 0; --y) {
        Block b = Block(blocks_[index(x, y, z)]);
        if (b != AIR && b != WATER && b != TREE) return y;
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
        box.min.x += step.x; box.max.x += step.x;
        if (collides(box)) {
            if (step.x > 0) {
                float f = std::floor(box.max.x + EPS) - 2 * radius;
                box.max.x = f + 2 * radius; box.min.x = f;
            } else if (step.x < 0) {
                float f = std::floor(box.min.x - EPS) + 1.0f;
                box.min.x = f; box.max.x = f + 2 * radius;
            }
            if (collides(box)) { box.min.x -= step.x; box.max.x -= step.x; }
            step.x = 0;
        }
        box.min.z += step.z; box.max.z += step.z;
        if (collides(box)) {
            if (step.z > 0) {
                float f = std::floor(box.max.z + EPS) - 2 * radius;
                box.max.z = f + 2 * radius; box.min.z = f;
            } else if (step.z < 0) {
                float f = std::floor(box.min.z - EPS) + 1.0f;
                box.min.z = f; box.max.z = f + 2 * radius;
            }
            if (collides(box)) { box.min.z -= step.z; box.max.z -= step.z; }
            step.z = 0;
        }
        box.min.y += step.y; box.max.y += step.y;
        if (collides(box)) {
            if (step.y < 0) {
                float top = std::floor(box.min.y - EPS) + 1.0f;
                box.min.y = top; box.max.y = top + height;
                onGround = true;
            } else if (step.y > 0) {
                float bottom = std::floor(box.max.y + EPS);
                box.max.y = bottom; box.min.y = bottom - height;
            }
            if (collides(box)) {
                box.min.y -= step.y; box.max.y -= step.y;
                if (step.y < 0) onGround = true;
            }
            step.y = 0;
        }
    }
    pos = (box.min + box.max) * 0.5f;
}

float World::raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist) const {
    constexpr float STEP = 0.10f;
    for (float t = 0.0f; t <= maxDist; t += STEP) {
        glm::vec3 p = origin + dir * t;
        if (solid(int(std::floor(p.x)), int(std::floor(p.y)), int(std::floor(p.z))))
            return t;
    }
    return maxDist;
}

glm::vec3 World::blockColor(Block b, int face) {
    static constexpr float shade[6] = {0.78f, 0.72f, 1.00f, 0.45f, 0.88f, 0.68f};
    glm::vec3 base(1.0f);
    switch (b) {
        case GRASS:          base = glm::vec3(0.34f, 0.62f, 0.28f); break;
        case DIRT:           base = glm::vec3(0.42f, 0.32f, 0.22f); break;
        case STONE:          base = glm::vec3(0.48f, 0.49f, 0.52f); break;
        case CONCRETE:       base = glm::vec3(0.72f, 0.72f, 0.70f); break;
        case WOOD:           base = glm::vec3(0.62f, 0.44f, 0.24f); break;
        case SAND:           base = glm::vec3(0.82f, 0.75f, 0.55f); break;
        case ASPHALT:        base = glm::vec3(0.25f, 0.26f, 0.27f); break;
        case ROOF:           base = glm::vec3(0.52f, 0.24f, 0.20f); break;
        case TREE:           base = glm::vec3(0.36f, 0.25f, 0.15f); break;
        case CONTAINER_RED:  base = glm::vec3(0.75f, 0.22f, 0.18f); break;
        case CONTAINER_BLUE: base = glm::vec3(0.20f, 0.38f, 0.70f); break;
        case WHITE_WALL:     base = glm::vec3(0.85f, 0.84f, 0.80f); break;
        case WATER:          base = glm::vec3(0.16f, 0.42f, 0.65f); break;
        default:             base = glm::vec3(1.0f); break;
    }
    return base * shade[face];
}

// ---- Erangel-style structures ----

void World::buildHouse(int x, int z, int w, int d, int floors, Block wall, bool pyramidRoof) {
    int padH = groundHeight(x + w / 2, z + d / 2);
    if (padH < int(SEA_LEVEL) + 1) return;
    int floorY = padH + 1;
    for (int zz = z - 1; zz <= z + d; ++zz)
        for (int xx = x - 1; xx <= x + w; ++xx)
            for (int y = floorY; y < floorY + floors * 3 + 3; ++y)
                set(xx, y, zz, AIR);
    for (int zz = z - 1; zz <= z + d; ++zz)
        for (int xx = x - 1; xx <= x + w; ++xx)
            set(xx, padH, zz, CONCRETE);

    int h = floors * 3;
    for (int y = floorY; y < floorY + h; ++y) {
        int ly = y - floorY;
        for (int zz = z; zz < z + d; ++zz) {
            for (int xx = x; xx < x + w; ++xx) {
                bool edge = (xx == x || xx == x + w - 1 || zz == z || zz == z + d - 1);
                if (!edge) continue;
                bool door = (zz == z + d - 1 && xx == x + w / 2 && ly < 2);
                bool window = (ly % 3 == 1 && ((xx == x || xx == x + w - 1) ? (zz - z) % 3 == 1
                                                                          : (xx - x) % 3 == 1));
                if (!door && !window) set(xx, y, zz, wall);
            }
        }
        if (floors > 1 && ly % 3 == 2)
            for (int xx = x; xx < x + w; ++xx)
                for (int zz = z; zz < z + d; ++zz)
                    set(xx, y, zz, CONCRETE); // floor slab
    }
    if (pyramidRoof) {
        for (int step = 0; step < (std::min(w, d) / 2); ++step) {
            for (int zz = z + step; zz < z + d - step; ++zz)
                for (int xx = x + step; xx < x + w - step; ++xx)
                    set(xx, floorY + h + step, zz, ROOF);
        }
    } else {
        for (int zz = z; zz < z + d; ++zz)
            for (int xx = x; xx < x + w; ++xx)
                set(xx, floorY + h, zz, ROOF);
    }
}

void World::buildWarehouse(int x, int z, int w, int d, int h) {
    int padH = groundHeight(x + w / 2, z + d / 2);
    if (padH < int(SEA_LEVEL) + 1) return;
    int floorY = padH + 1;
    for (int zz = z - 1; zz <= z + d; ++zz)
        for (int xx = x - 1; xx <= x + w; ++xx)
            for (int y = floorY; y < floorY + h + 1; ++y)
                set(xx, y, zz, AIR);
    for (int zz = z; zz < z + d; ++zz)
        for (int xx = x; xx < x + w; ++xx)
            set(xx, padH, zz, CONCRETE);
    for (int y = floorY; y < floorY + h; ++y) {
        for (int xx = x; xx < x + w; ++xx) {
            bool door = (xx >= x + w / 2 - 2 && xx <= x + w / 2 + 2 && y < floorY + 4);
            if (!door) { set(xx, y, z, CONCRETE); set(xx, y, z + d - 1, CONCRETE); }
        }
        for (int zz = z; zz < z + d; ++zz) {
            if (y < floorY + 4 && zz >= z + d / 2 - 2 && zz <= z + d / 2 + 2) continue;
            set(x, y, zz, CONCRETE); set(x + w - 1, y, zz, CONCRETE);
        }
    }
    for (int zz = z; zz < z + d; ++zz)
        for (int xx = x; xx < x + w; ++xx)
            set(xx, floorY + h, zz, ROOF);
}

void World::buildContainer(int x, int z, Block color, bool alongX) {
    int w = alongX ? 6 : 3, d = alongX ? 3 : 6;
    int base = groundHeight(x + w / 2, z + d / 2);
    if (base < int(SEA_LEVEL) + 1) return;
    for (int y = base + 1; y <= base + 3; ++y)
        for (int zz = z; zz < z + d; ++zz)
            for (int xx = x; xx < x + w; ++xx) {
                bool rib = ((alongX ? xx : zz) % 2 == 0);
                set(xx, y, zz, rib ? color : (color == CONTAINER_RED ? ROOF : CONTAINER_BLUE));
            }
}

void World::buildRoad(float x0, float z0, float x1, float z1, std::vector<uint8_t>& roadMask) {
    float len = std::hypot(x1 - x0, z1 - z0);
    int steps = std::max(1, int(len / 0.7f));
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) / steps;
        int px = int(x0 + (x1 - x0) * t);
        int pz = int(z0 + (z1 - z0) * t);
        for (int dz = -3; dz <= 3; ++dz)
            for (int dx = -3; dx <= 3; ++dx) {
                if (dx * dx + dz * dz > 10) continue;
                int cx = px + dx, cz = pz + dz;
                if (!inBounds(cx, 0, cz)) continue;
                roadMask[size_t(cz) * WORLD_SIZE + cx] = 1;
                int gh = groundHeight(cx, cz);
                if (gh < int(SEA_LEVEL) + 1) continue;
                for (int y = gh + 1; y <= std::min(gh + 2, WORLD_HEIGHT - 2); ++y)
                    set(cx, y, cz, AIR);
                set(cx, gh, cz, ASPHALT);
            }
    }
}

void World::generate(uint32_t seed) {
    blocks_.assign(size_t(WORLD_SIZE) * WORLD_SIZE * WORLD_HEIGHT, uint8_t(AIR));
    trees_.clear();
    pois_ = {
        {"Pochinki",      512, 490},
        {"School",        575, 455},
        {"Rozhok",        640, 535},
        {"Georgopol",     215, 405},
        {"Mylta",         735, 660},
        {"Primorsk",      770, 330},
        {"Ferry Pier",    330, 555},
        {"Stalber",       340, 225},
        {"Quarry",        420, 625},
        {"Lipovka",       650, 275},
        {"Gatka",         290, 690},
        {"Military Base", 500, 885},
    };

    // 1. Island, beaches, southern military island, sea channel.
    for (int z = 0; z < WORLD_SIZE; ++z) {
        for (int x = 0; x < WORLD_SIZE; ++x) {
            float nx = (x - 512.0f) / 420.0f;
            float nz = (z - 495.0f) / 390.0f;
            float warp = (fbm(x / 130.0f, z / 130.0f, seed + 11) - 0.5f) * 0.42f;
            float island = 1.0f - (nx * nx + nz * nz) + warp;

            float mx = (x - 500.0f) / 120.0f;
            float mz = (z - 885.0f) / 95.0f;
            float mil = 1.0f - (mx * mx + mz * mz)
                      + (fbm(x / 55.0f, z / 55.0f, seed + 33) - 0.5f) * 0.18f;

            float land = std::max(island, mil);
            float channel = std::exp(-std::pow((z - 785.0f) / 17.0f, 2.0f))
                          * std::clamp(1.0f - std::abs(x - 500.0f) / 230.0f, 0.0f, 1.0f);
            land -= channel * 1.6f;

            int top;
            if (land > 0.0f) {
                float hills = fbm(x / 85.0f, z / 85.0f, seed) * 15.0f
                            + fbm(x / 28.0f, z / 28.0f, seed + 7) * 4.0f;
                top = int(SEA_LEVEL + 1.0f
                          + std::min(1.0f, land * 2.2f) * (1.5f + hills));
                top = std::clamp(top, int(SEA_LEVEL) + 1, WORLD_HEIGHT - 9);
            } else {
                top = std::clamp(int(SEA_LEVEL - 1.0f + land * 3.0f), 0, int(SEA_LEVEL) - 1);
            }
            for (int y = 0; y <= top; ++y) {
                Block b = STONE;
                if (y == top) b = (top <= int(SEA_LEVEL) + 1) ? SAND : GRASS;
                else if (y >= top - 3) b = (top <= int(SEA_LEVEL) + 1) ? SAND : DIRT;
                set(x, y, z, b);
            }
        }
    }

    // 2. Road network connecting named locations.
    std::vector<uint8_t> roadMask(size_t(WORLD_SIZE) * WORLD_SIZE, 0);
    auto road = [&](const char* a, const char* b) {
        POI pa{}, pb{};
        for (const auto& p : pois_) {
            if (std::strcmp(p.name, a) == 0) pa = p;
            if (std::strcmp(p.name, b) == 0) pb = p;
        }
        buildRoad(pa.x, pa.z, pb.x, pb.z, roadMask);
    };
    road("Pochinki", "School");
    road("School", "Rozhok");
    road("Pochinki", "Georgopol");
    road("Pochinki", "Mylta");
    road("Pochinki", "Stalber");
    road("Pochinki", "Quarry");
    road("Pochinki", "Military Base");
    road("Georgopol", "Gatka");
    road("Gatka", "Ferry Pier");
    road("Stalber", "Lipovka");
    road("Lipovka", "Primorsk");
    road("Primorsk", "Mylta");
    road("School", "Lipovka");

    // Bridge across the sea channel to Military Base.
    for (int z = 765; z <= 805; ++z)
        for (int x = 490; x <= 510; ++x) {
            roadMask[size_t(z) * WORLD_SIZE + x] = 1;
            set(x, int(SEA_LEVEL) + 2, z, ASPHALT);
            set(x, int(SEA_LEVEL) + 1, z, CONCRETE);
            if (x == 490 || x == 510)
                for (int y = int(SEA_LEVEL) + 3; y <= int(SEA_LEVEL) + 4; ++y)
                    set(x, y, z, CONCRETE);
        }

    // 3. Named towns & compounds.
    // Pochinki: dense central town with houses, apartments and a church square.
    buildHouse(488, 466, 10, 8, 2, CONCRETE, true);
    buildHouse(516, 466, 9, 8, 2, WOOD, true);
    buildHouse(474, 496, 12, 9, 2, WHITE_WALL, true);
    buildHouse(526, 498, 10, 10, 3, CONCRETE, false);
    buildHouse(492, 514, 11, 8, 2, ROOF, true);
    buildWarehouse(520, 518, 14, 10, 6);
    buildHouse(506, 484, 8, 8, 1, WHITE_WALL, true); // central chapel
    // School: big main building + courtyard
    buildHouse(556, 438, 20, 16, 3, CONCRETE, false);
    buildHouse(580, 468, 11, 9, 2, WHITE_WALL, true);
    // Rozhok
    buildHouse(620, 520, 10, 9, 2, WOOD, true);
    buildHouse(644, 526, 9, 8, 2, CONCRETE, true);
    buildHouse(628, 546, 11, 8, 2, WHITE_WALL, true);
    // Georgopol: port warehouses + shipping container stacks
    buildWarehouse(190, 380, 20, 12, 7);
    buildWarehouse(222, 420, 18, 12, 7);
    for (int i = 0; i < 5; ++i) {
        buildContainer(195 + i * 8, 405, i % 2 ? CONTAINER_RED : CONTAINER_BLUE, true);
        buildContainer(195 + i * 8, 410, i % 2 ? CONTAINER_BLUE : CONTAINER_RED, true);
    }
    // Primorsk: coastal houses + containers
    buildHouse(748, 315, 11, 9, 2, WHITE_WALL, true);
    buildHouse(774, 340, 10, 8, 2, CONCRETE, true);
    for (int i = 0; i < 4; ++i)
        buildContainer(752 + i * 7, 360, CONTAINER_BLUE, true);
    // Mylta
    buildHouse(715, 645, 10, 9, 2, CONCRETE, true);
    buildHouse(740, 660, 12, 9, 3, WHITE_WALL, false);
    buildHouse(720, 678, 9, 8, 2, WOOD, true);
    buildWarehouse(752, 680, 14, 10, 6);
    // Stalber (hilly northwest)
    buildHouse(328, 212, 10, 9, 2, WOOD, true);
    buildHouse(350, 238, 9, 8, 2, CONCRETE, true);
    // Lipovka
    buildHouse(640, 265, 10, 8, 2, WHITE_WALL, true);
    buildHouse(662, 282, 9, 8, 2, WOOD, true);
    // Gatka + Ferry Pier
    buildHouse(280, 680, 10, 8, 2, CONCRETE, true);
    buildWarehouse(305, 700, 12, 9, 5);
    buildWarehouse(322, 550, 14, 8, 5);
    // Quarry: carved stepped stone pit
    for (int step = 0; step < 4; ++step) {
        int r = 24 - step * 5;
        for (int z = 625 - r; z <= 625 + r; ++z)
            for (int x = 420 - r; x <= 420 + r; ++x) {
                int gh = groundHeight(x, z);
                if (gh >= int(SEA_LEVEL) + 3)
                    for (int y = gh; y > gh - step - 1 && y > 0; --y)
                        set(x, y, z, y == gh - step ? STONE : AIR);
            }
    }
    // Military Base: hangars, barracks, radar tower, perimeter wall
    buildWarehouse(455, 855, 22, 14, 8);
    buildWarehouse(505, 855, 22, 14, 8);
    buildHouse(470, 890, 14, 10, 2, CONCRETE, false);
    buildHouse(515, 890, 14, 10, 2, CONCRETE, false);
    for (int y = 0; y < 22; ++y)
        for (int dz = 0; dz < 3; ++dz)
            for (int dx = 0; dx < 3; ++dx)
                set(500 + dx, groundHeight(500, 875) + 1 + y, 875 + dz,
                    (y % 4 == 0) ? CONCRETE : WHITE_WALL);

    // Scattered countryside barns & sheds
    for (int i = 0; i < 45; ++i) {
        int x = 120 + int(hash2(i, 41, seed) * 780);
        int z = 120 + int(hash2(i, 42, seed) * 640);
        if (roadMask[size_t(z) * WORLD_SIZE + x]) continue;
        if (groundHeight(x, z) < int(SEA_LEVEL) + 2) continue;
        buildHouse(x, z, 7 + int(hash2(i, 43, seed) * 5),
                   6 + int(hash2(i, 44, seed) * 5),
                   1 + int(hash2(i, 45, seed) * 2),
                   i % 3 == 0 ? WOOD : WHITE_WALL, true);
    }

    // 4. Forests: deterministic clusters, avoiding roads and towns.
    for (int z = 40; z < WORLD_SIZE - 40; z += 2) {
        for (int x = 40; x < WORLD_SIZE - 40; x += 2) {
            if (roadMask[size_t(z) * WORLD_SIZE + x]) continue;
            int gh = groundHeight(x, z);
            if (gh < int(SEA_LEVEL) + 2 || gh > 30) continue;
            bool nearPoi = false;
            for (const auto& p : pois_) {
                if (std::hypot(x - p.x, z - p.z) < 42.0f) { nearPoi = true; break; }
            }
            if (nearPoi) continue;
            float forest = fbm(x / 58.0f, z / 58.0f, seed + 99)
                         + 0.12f * fbm(x / 17.0f, z / 17.0f, seed + 5);
            if (forest > 0.62f && hash2(x, z, seed + 77) < 0.075f) {
                int th = 3 + int(hash2(x, z, seed + 78) * 3);
                for (int y = gh + 1; y <= gh + th; ++y) set(x, y, z, TREE);
                trees_.push_back({x + 0.5f, float(gh + 1), z + 0.5f,
                                  0.85f + hash2(x, z, seed + 79) * 0.55f});
            }
        }
    }
}

} // namespace akill
