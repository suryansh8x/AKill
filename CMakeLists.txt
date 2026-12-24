cmake_minimum_required(VERSION 3.20)
project(AKill LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(SDL2 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FREETYPE REQUIRED IMPORTED_TARGET freetype2)
pkg_check_modules(PNG REQUIRED IMPORTED_TARGET libpng)

# Shared simulation code compiled into BOTH client and server.
add_library(akill_common STATIC
    common/world.cpp
)
target_include_directories(akill_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/common)
target_link_libraries(akill_common PUBLIC glm::glm)

# Client: renderer, input, local prediction
add_executable(akill_client client/main.cpp)
target_include_directories(akill_client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/client)
target_link_libraries(akill_client PRIVATE
    akill_common
    SDL2::SDL2
    GLEW::GLEW
    OpenGL::GL
    enet
    PkgConfig::FREETYPE
    PkgConfig::PNG
)

# Server: authoritative simulation, ENet
add_executable(akill_server server/main.cpp)
target_link_libraries(akill_server PRIVATE
    akill_common
    enet
)
