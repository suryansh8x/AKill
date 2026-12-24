#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace akill {

// Erangel-inspired 1024m x 1024m island.
constexpr int   CHUNK_SIZE   = 16;
constexpr int   WORLD_CHUNKS = 64;
constexpr int   WORLD_SIZE   = CHUNK_SIZE * WORLD_CHUNKS;
constexpr int   WORLD_HEIGHT = 56;
constexpr float SEA_LEVEL    = 4.0f;

enum Block : uint8_t {
    AIR            = 0,
    GRASS          = 1,
    DIRT           = 2,
    STONE          = 3,
    CONCRETE       = 4,
    WOOD           = 5,
    SAND           = 6,
    ASPHALT        = 7,
    ROOF           = 8,
    TREE           = 9,
    CONTAINER_RED  = 10,
    CONTAINER_BLUE = 11,
    WHITE_WALL     = 12,
    WATER          = 13,
};

struct AABB {
    glm::vec3 min;
    glm::vec3 max;
};

struct POI {
    const char* name;
    float x, z;
};

struct TreePos {
    float x, y, z;
    float scale;
};

class World {
public:
    void generate(uint32_t seed = 1337);

    Block get(int x, int y, int z) const;
    bool  solid(int x, int y, int z) const;
    bool  inBounds(int x, int y, int z) const;

    int groundHeight(int x, int z) const;
    void moveBody(glm::vec3& pos, const glm::vec3& delta,
                  float radius, float height, bool& onGround) const;
    float raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist) const;

    static glm::vec3 blockColor(Block b, int face);

    const std::vector<POI>& pois() const { return pois_; }
    const std::vector<TreePos>& trees() const { return trees_; }

private:
    std::vector<uint8_t> blocks_;
    std::vector<POI> pois_;
    std::vector<TreePos> trees_;

    static int index(int x, int y, int z) {
        return (y * WORLD_SIZE + z) * WORLD_SIZE + x;
    }
    void set(int x, int y, int z, Block b);
    bool collides(const AABB& box) const;
    AABB makeBox(const glm::vec3& pos, float radius, float height) const;

    void buildHouse(int x, int z, int w, int d, int floors, Block wall, bool pyramidRoof);
    void buildWarehouse(int x, int z, int w, int d, int h);
    void buildContainer(int x, int z, Block color, bool alongX);
    void buildRoad(float x0, float z0, float x1, float z1, std::vector<uint8_t>& roadMask);
};

} // namespace akill
