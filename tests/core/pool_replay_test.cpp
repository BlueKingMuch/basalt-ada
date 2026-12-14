#include "basalt/core/plan/pools.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>

using namespace basalt::core::plan;

static int failures;
#define CHECK(test) do { if (!(test)) { std::printf("check failed on line %d\n", __LINE__); ++failures; } } while (0)

enum class Failure { None, Abort, Yield, Refused, Throw, Issue, Wait, Publish };

static void read(Pools& pools, Failure failure, bool cancel = false) {
    struct Part { std::vector<std::pair<int, int>> lent; };
    std::array<Part, 2> parts;
    const auto before = pools;
    const std::array<int, 4> saved{4, 1, 4, 3};  // the same slot number on two cards
    auto host = saved, device = saved;
    bool failed = false;
    int waits = 0;
    auto interrupt = [&](Failure step) {
        if (failed || failure != step) return false;
        return failed = true;
    };
    const auto run = [&] {
        Loans loans;
        LoanGuard guard([&] {
            return return_slots(parts, host, [&](Part& p) {
                return &p != &parts.front() || !interrupt(Failure::Issue);
            }, [&](Part&) {
                ++waits;
                return !interrupt(Failure::Wait);
            }, [&] {
                if (interrupt(Failure::Publish)) return false;
                device = host;
                return true;
            }) && loans.settle();
        });
        CHECK(loans.take(pools.vram.at(7), 601, 0));
        parts[0].lent.emplace_back(0, host[0]);
        host[0] = -1;
        CHECK(loans.take(pools.vram.at(19), 867, 0));
        parts[1].lent.emplace_back(2, host[2]);
        host[2] = -1;
        device = host;
        const auto during = pools;
        // Two successive chunks with decode between them retain both
        // original slot lists and one claim on each pool.
        for (int chunk = 0; chunk < 2; ++chunk) {
            CHECK(keep_loan(2, 1, 3));
            CHECK(!keep_loan(3, 1, 3) && !keep_loan(0, 1, 3));
            CHECK(host == device && host[0] == -1 && host[2] == -1 && pools == during);
            CHECK(pools.valid() && pools.vram.at(19).loaned == 867 && waits == 0);
            if (chunk && (failure == Failure::Yield || failure == Failure::Refused)) return;
        }
        {
            Loans nested;
            LoanGuard back([&] { return nested.settle(); });
            CHECK(nested.take(pools.vram.at(7), 0, 257));
            CHECK(nested.take(pools.pinned, 0, 38));
            CHECK(!nested.take(pools.pinned, 0, 1));
            CHECK(pools.valid() && pools.vram.at(7).loaned == 858);
            if (cancel || failure == Failure::Abort) return;
            if (failure == Failure::Throw) throw std::runtime_error("cancelled");
        }
        CHECK(during == pools);
        CHECK(guard.close() == (failure == Failure::None));
        if (failed) CHECK(waits == 2 && pools == during && !parts.front().lent.empty());
    };
    try { run(); } catch (const std::runtime_error&) { CHECK(failure == Failure::Throw); }
    CHECK(pools.valid() && pools == before);
    CHECK(host == saved && device == saved && parts[0].lent.empty() && parts[1].lent.empty());
    CHECK(waits == (failed ? 4 : 2));
}

int main() {
    Pools pools;
    CHECK(pools.vram[7].add(602, 11, 258));
    CHECK(pools.vram[19].add(800, 22, 111));
    CHECK(pools.vram[19].add(67, 0, 0));
    CHECK(pools.pinned.add(1234, 8, 38));
    const auto initial = pools;
    CHECK(!pools.pinned.add(UINT64_MAX, 0, 0));
    CHECK(!Loans{}.take(pools.pinned, 1235, 0));
    CHECK(!(Pool{UINT64_MAX, UINT64_MAX, 1, 0, UINT64_MAX}).valid());
    for (auto f : {Failure::None, Failure::Abort, Failure::Yield, Failure::Refused, Failure::Issue, Failure::Wait, Failure::Publish, Failure::Throw, Failure::None}) {
        read(pools, f);
        if (f == Failure::Issue || f == Failure::Wait || f == Failure::Publish) read(pools, f, true);
        CHECK(pools == initial);
    }
    return failures != 0;
}
