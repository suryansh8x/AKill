# AKill

A PUBG-like battle royale with Krunker-style blocky graphics, written in C++.

Planned stack: C++20, CMake, SDL2 + OpenGL 4.5 + GLM, ENet (UDP), Dear ImGui.

## Layout
- `common/` — shared types, map format, physics, serialization (used by both client and server)
- `client/` — window, input, renderer, prediction, HUD, audio
- `server/` — authoritative simulation, area of interest, lag compensation, match state
- `tools/` — latency simulator, bot client, map generator

## Build
TODO
