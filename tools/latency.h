#pragma once

#include <enet/enet.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <vector>

namespace akill {

// Optional client-side delay/jitter/loss simulator.
// Reliable packets are only delayed (never dropped) so ENet's reliability
// layer stays intact; packet loss applies to the unreliable channels.
class LatencySim {
public:
    void configure(double latencyMs, double jitterMs, double loss) {
        latency_ = latencyMs / 1000.0;
        jitter_ = jitterMs / 1000.0;
        loss_ = std::clamp(loss, 0.0, 1.0);
        enabled_ = (latency_ > 0.0 || jitter_ > 0.0 || loss_ > 0.0);
    }

    bool enabled() const { return enabled_; }

    bool send(ENetPeer* peer, uint8_t channel, const void* data, size_t len,
              bool reliable, double now) {
        if (!enabled_) {
            ENetPacket* p = enet_packet_create(data, len,
                                               reliable ? ENET_PACKET_FLAG_RELIABLE : 0);
            return enet_peer_send(peer, channel, p) == 0;
        }
        if (!reliable && drop()) return false;
        const auto* b = static_cast<const uint8_t*>(data);
        out_.push_back({peer, channel, reliable,
                        std::vector<uint8_t>(b, b + len), now + delay()});
        return true;
    }

    void holdIncoming(const void* data, size_t len, double now) {
        const auto* b = static_cast<const uint8_t*>(data);
        in_.push_back({std::vector<uint8_t>(b, b + len),
                       enabled_ ? now + delay() : now});
    }

    void update(double now,
                const std::function<void(const std::vector<uint8_t>&)>& onIncoming) {
        for (auto it = out_.begin(); it != out_.end(); ) {
            if (it->deliverAt <= now) {
                ENetPacket* p = enet_packet_create(it->data.data(), it->data.size(),
                                                   it->reliable ? ENET_PACKET_FLAG_RELIABLE : 0);
                enet_peer_send(it->peer, it->channel, p);
                it = out_.erase(it);
            } else ++it;
        }
        for (auto it = in_.begin(); it != in_.end(); ) {
            if (it->deliverAt <= now) {
                onIncoming(it->data);
                it = in_.erase(it);
            } else ++it;
        }
    }

private:
    struct Outgoing {
        ENetPeer* peer;
        uint8_t channel;
        bool reliable;
        std::vector<uint8_t> data;
        double deliverAt;
    };
    struct Incoming {
        std::vector<uint8_t> data;
        double deliverAt;
    };

    bool drop() {
        return loss_ > 0.0 &&
               std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < loss_;
    }
    double delay() {
        double j = jitter_ > 0.0
                   ? std::uniform_real_distribution<double>(-jitter_, jitter_)(rng_)
                   : 0.0;
        return std::max(0.0, latency_ + j);
    }

    bool enabled_ = false;
    double latency_ = 0.0, jitter_ = 0.0, loss_ = 0.0;
    std::mt19937 rng_{std::random_device{}()};
    std::deque<Outgoing> out_;
    std::deque<Incoming> in_;
};

} // namespace akill
