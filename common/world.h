#pragma once

#include <stdint.h>
#include <glm/glm.hpp>
#include <sys/types.h>
#include <vector>

namespace akill {
    constexpr int CHUNK_SIZE = 16;
    constexpr int WORLD_CHUNKS = 32;
    constexpr int WORLD_SIZE = CHUNK_SIZE * WORLD_CHUNKS;
    constexpr int WORLD_HEIGHT = 48;
    constexpr float BLOCK = 1.0f;

    enum Block : u_int8_t {
        AIR = 0,
        GRASS = 1,
        DIRT = 2,
        STONE = 3,
        CONCRETE = 4,
        WOOD = 5,
    };

    struct AABB {
        glm::vec3 min;
        glm::vec3 max;
    };

    class World {
    public:
        void generate(u_int32_t seed = 1337);

        Block get(int x , int y, int z) const;
        bool solid(int x, int y, int z) const;
        bool inBounds(int x, int y, int z) const;

        int groundHeight(int x, int z) const;

        void moveBody(glm::vec3& pos, const glm::vec3& delta, float radius, float height, bool& onGround) const;

        // Distance to first solid block along ray, or maxDist if none.
        float raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist) const;

        static glm::vec3 blockColor(Block b, int face);

    private:
        std::vector<u_int8_t> blocks_;
        static int index(int x, int y, int z) {
            return (y * WORLD_SIZE + z) * WORLD_SIZE + x;
        }
        bool collides(const AABB& box) const;
        AABB makeBox(const glm::vec3& pos, float radius, float height) const;
    };
}
