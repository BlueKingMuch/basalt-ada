#include "basalt/core/plan/observation.hpp"

#include <cstdio>

using namespace basalt::core::plan;

static int failures;
#define CHECK(test) do { if (!(test)) { std::printf("check failed on line %d\n", __LINE__); ++failures; } } while (0)

int main() {
    ProducerJoin join;
    join.add(-1, 5);
    join.add(0, 3);
    join.add(1, 4);
    CHECK(join.last == -1 && join.marginal_ms() == 1);
    join.add(2, 6);
    CHECK(join.last == 2 && join.marginal_ms() == 1);
    join.add(3, 6);
    CHECK(join.marginal_ms() == 0);

    Observation w;
    w.begin(Phase::Decode, 1, 8);
    w.wall_ms = 10;
    w.gpu(8, 3);
    w.tokens = 5;
    w.host.record(101, 4, 1);
    w.cpu(4, 6);
    CHECK(w.gpu_ms == 8 && w.gpu_core_ms == 5);
    CHECK(w.peers.empty() && w.host.covered.bytes == 76 && w.host.exposed.bytes == 25);
    CHECK(w.host.covered.ms == 3 && w.host.exposed.ms == 1 && w.cpu_tail_ms == 4);

    const auto stage_tail = w.host.exposed;
    CHECK(w.host.bytes_during_core(stage_tail) == 76);
    w.host.record(20, 2, 2);
    CHECK(w.host.bytes_during_core(stage_tail) == 96);
    CHECK(w.host.bytes_during_core({}) == 121);

    w.begin(Phase::Decode, 4, 24);
    CHECK(w.slots == 4 && w.rows == 24 && !w.tokens && !w.gpu_ms && !w.wall_ms && !w.cpu_ms);
    CHECK(!w.host.covered.bytes && !w.host.exposed.ms);
    for (int kept : {2, 4, 5, 1}) w.tokens += kept;
    w.cpu(4, 1);
    w.cpu(2, -1);
    w.peer(7).record(120, 6, 2);
    w.peer(2).record(200, 3, 5);
    w.peer(7).record(30, 2, 0);
    CHECK(w.tokens == 12 && w.cpu_ms == 6 && w.cpu_tail_ms == 1);
    CHECK(w.peers.size() == 2 && w.peer(2).exposed.bytes == 200 && !w.peer(2).covered.bytes);
    CHECK(w.peer(7).exposed.ms == 2 && w.peer(7).covered.ms == 6 && w.peer(7).covered.bytes == 110);
    CHECK(w.peer(7).exposed.bytes == 40);

    w.begin(Phase::Prefill, 1, 18000);
    CHECK(w.peers.empty() && !w.tokens && !w.cpu_tail_ms);
    w.tokens = w.rows;
    w.wall_ms = 11;
    w.gpu(8, 3);
    w.host.record(123, 0, 0);
    w.peer(7).record(123, 2, 0);
    Observation stage;
    stage.begin(Phase::Prefill, 1, w.rows);
    stage.wall_ms = 6;
    stage.gpu(6, 9);
    stage.tokens = stage.rows;
    stage.host.record(200, 2, 2);
    stage.kv_history.record(100, 1, 1);
    stage.peer(7).record(321, 3, 3);
    w.merge_work(stage);
    CHECK(w.phase == Phase::Prefill && w.tokens == 18000 && w.wall_ms == 11 && w.gpu_ms == 14);
    CHECK(w.gpu_core_ms == 5);
    CHECK(w.host.covered.bytes == 123 && w.host.exposed.bytes == 200);
    CHECK(w.kv_history.exposed.ms == 1 && w.kv_history.exposed.bytes == 100);
    CHECK(w.peers.size() == 1 && w.peer(7).covered.bytes == 123 && w.peer(7).exposed.bytes == 321);
    w.begin(Phase::Decode, 1, 1);
    CHECK(w.phase == Phase::Decode && w.peers.empty() && !w.tokens && !w.host.exposed.bytes);
    CHECK(!w.kv_history.exposed.ms && !w.kv_history.exposed.bytes);

    // Layer 2: the CPU ends 3 ms after the device's share, the peer 1 ms
    // after it. Layer 0 is covered. Layer 5 only waits for a staged copy.
    CHECK(w.layers.empty());
    auto& exposed = w.layer(2);
    exposed.cover_ms = 2;
    exposed.wait_ms = 4;
    exposed.cpu(5, 3);
    exposed.peer(7, 3, 1);
    w.layer(0).cover_ms = 6;
    w.layer(0).cpu(4, -2);
    w.layer(0).peer(7, 2, 5);
    w.layer(5).staged(300, 3, 2);
    w.layer(5).staged(100, 1, 4);
    CHECK(w.layers.size() == 6 && !w.layers[1].cover_ms && w.layers[1].peers.empty());
    auto last = w.layers[2].join();
    CHECK(last.last == -1 && last.first_ms == 3 && last.second_ms == 1 && last.marginal_ms() == 2);
    CHECK(w.layers[2].cpu_ms == 5 && w.layers[2].cpu_tail_ms == 3 && w.layers[2].peers.front().service_ms == 3);
    last = w.layers[0].join();
    CHECK(last.first_ms == 2 && last.last == 7 && !w.layers[0].cpu_tail_ms && w.layers[0].peers.front().tail_ms == 2);
    CHECK(w.layers[5].staged_ms == 4 && w.layers[5].staged_exposed_ms == 3 && !w.layers[5].join().first_ms);
    CHECK(w.layers[5].staged_bytes == 400 && !w.layers[2].staged_bytes);
    w.layer(2).peer(9, 9, 6);
    last = w.layers[2].join();
    CHECK(last.last == 9 && last.marginal_ms() == 3 && w.layers[2].peers.size() == 2);

    // A later stage owns other layers. A second chunk repeats a layer.
    Observation part;
    part.begin(Phase::Prefill, 1, 64);
    part.layer(7).cover_ms = 1;
    part.layer(7).wait_ms = 2;
    part.layer(7).cpu(3, 2);
    part.layer(7).peer(9, 4, 3);
    part.layer(2).cover_ms = 1;
    part.layer(2).cpu(2, 1);
    part.layer(2).peer(7, 1, 1);
    part.layer(2).staged(50, 2, 1);
    w.merge_work(part);
    CHECK(w.layers.size() == 8 && w.layers[7].cpu_tail_ms == 2 && w.layers[7].join().last == 9);
    CHECK(w.layers[7].join().marginal_ms() == 1 && w.layers[7].wait_ms == 2);
    CHECK(w.layers[2].cover_ms == 3 && w.layers[2].cpu_ms == 7 && w.layers[2].cpu_tail_ms == 4);
    CHECK(w.layers[2].staged_ms == 2 && w.layers[2].staged_exposed_ms == 1 && w.layers[2].peers.size() == 2);
    CHECK(w.layers[2].staged_bytes == 50 && w.layers[5].staged_bytes == 400);
    last = w.layers[2].join();
    CHECK(last.last == 9 && last.first_ms == 6 && last.second_ms == 4);
    CHECK(w.layers[2].peers.front().device == 7 && w.layers[2].peers.front().tail_ms == 2);
    CHECK(w.layers[0].cover_ms == 6 && w.layers[5].staged_ms == 4);

    w.begin(Phase::Decode, 2, 2);
    CHECK(w.layers.size() == 8);
    for (const auto& l : w.layers)
        CHECK(!l.cover_ms && !l.wait_ms && !l.cpu_ms && !l.cpu_tail_ms && !l.staged_ms && !l.staged_exposed_ms &&
              !l.staged_bytes && l.peers.empty() && !l.join().first_ms);
    return failures != 0;
}
