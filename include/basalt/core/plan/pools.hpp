#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace basalt::core::plan {

// Managed bytes. A loan changes ownership inside a pool, never its capacity.
struct Pool {
    uint64_t capacity = 0, resident = 0, scratch = 0, loaned = 0, free = 0;

    bool valid() const {
        return resident <= capacity && scratch <= capacity - resident &&
               loaned <= capacity - resident - scratch && free == capacity - resident - scratch - loaned;
    }
    bool add(uint64_t held, uint64_t work, uint64_t available) {
        const auto room = (std::numeric_limits<uint64_t>::max)() - capacity;
        if (held > room || work > room - held || available > room - held - work) return false;
        capacity += held + work + available;
        resident += held;
        scratch += work;
        free += available;
        return true;
    }
    bool operator==(const Pool&) const = default;
};

struct Pools {
    std::map<int, Pool> vram;
    Pool pinned;

    bool valid() const {
        for (const auto& entry : vram)
            if (!entry.second.valid()) return false;
        return pinned.valid();
    }
    bool operator==(const Pools&) const = default;
};

inline bool keep_loan(int64_t rounds, double tail_ms, double restore_and_lend_ms) {
    return rounds > 0 && rounds * tail_ms < restore_and_lend_ms;
}

// One set of claims per scope. The caller settles only after copies, residency
// publication and buffer return have succeeded. Other scopes can remain live.
class Loans {
    struct Entry {
        Pool* pool;
        uint64_t cache, own;
    };
    std::vector<Entry> entries_;

public:
    Loans() = default;
    Loans(const Loans&) = delete;
    Loans& operator=(const Loans&) = delete;
    bool take(Pool& pool, uint64_t cache, uint64_t own) {
        if (!pool.valid() || cache > pool.resident || own > pool.free) return false;
        entries_.push_back({&pool, cache, own});
        pool.resident -= cache;
        pool.free -= own;
        pool.loaned += cache + own;
        return true;
    }
    bool settle() {
        while (!entries_.empty()) {
            const auto [p, cache, own] = entries_.back();
            if (!p->valid() || p->loaned < cache + own) return false;
            p->loaned -= cache + own;
            p->resident += cache;
            p->free += own;
            entries_.pop_back();
        }
        return true;
    }
};

// A failed explicit close leaves the guard armed for cleanup on the error path.
template<class Return>
class LoanGuard {
    Return restore_;
    bool open_ = true;
public:
    explicit LoanGuard(Return restore) : restore_(std::move(restore)) {}
    LoanGuard(const LoanGuard&) = delete;
    LoanGuard& operator=(const LoanGuard&) = delete;
    ~LoanGuard() {
        // Cancellation can unwind before the normal explicit close. A
        // partial issue must still drain and retry its unpublished return.
        if (!close()) (void) close();
    }
    bool close() {
        if (open_ && restore_()) open_ = false;
        return !open_;
    }
};

// Queue all participants before waiting on any. Drain even after partial issue.
// Keep the original pairs until every device has acknowledged the restored table.
template<class Parts, class Table, class Issue, class Wait, class Publish>
bool return_slots(Parts& parts, Table& host, Issue issue, Wait wait, Publish publish) {
    bool any = false, ok = true;
    for (auto& p : parts)
        if (!p.lent.empty()) {
            any = true;
            if (!issue(p)) ok = false;
        }
    if (!any) return true;
    for (auto& p : parts)
        if (!p.lent.empty() && !wait(p)) ok = false;
    if (!ok) return false;
    for (const auto& p : parts)
        for (const auto& [index, slot] : p.lent) host[index] = slot;
    if (!publish()) return false;
    for (auto& p : parts) p.lent.clear();
    return true;
}

}  // namespace basalt::core::plan
