// src/models/qwen4exp/serve/qfn_read.hpp - one prompt part's read: the prompt path's buffers lent from the expert cache (or
// the stages' tiers), the read on the main card or across the cards, and the buffers given back.
#pragma once

#include "qfn_engine.hpp"
#include "basalt/core/plan/pools.hpp"

namespace basalt::models::qwen4exp::serve {

class QfnRead {
public:
    using PfPart = QfnEngine::PfPart;
    /// `ids`: the prompt's tokens indexed by position (valid from the part's first), `view`: the session state the part is
    /// read into, `last`: the position of the prompt's last token (the one its first window feeds).
    QfnRead(QfnEngine& rt, basalt::core::SessionState* view, const int64_t* ids, int64_t last)
        : rt_(rt), view(view), ids(ids), last(last) {}

    ~QfnRead();

    /// Positions [a0, b0) read into the session (across the cards when the part is long enough and they are idle).
    bool read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e,
              basalt::model::PrefillYield* interrupt = nullptr);
    /// The prompt is read: every lent slot gets its expert back and the memory of its own goes.
    bool finish(std::string& e);
    struct SplitPlan {
        int64_t chunk = 0, head = 0;
        int stages = 0;
        std::vector<int> cuts;
        std::vector<QfnEngine::SplitRegion> regions;
    };

    friend class QfnEngine;

private:
    bool publish(std::string& e);
    bool refill(std::string& e);
    bool snapshot(basalt::core::plan::Pools& out) const;
    uint64_t room_ = 0;
    std::vector<int32_t> original_;
    bool close_read(bool success, int64_t pos, int64_t rows, std::string& e);
    basalt::core::plan::Pools before_, pools_;
    basalt::core::plan::Loans loans_;
    bool read_part(int64_t a0, int64_t b0, std::string& e);
    bool lend(int64_t tokens, std::string& e, int64_t chunk = 0, int64_t head = 0,
              int64_t pos0 = -1, int64_t pos_end = 0);
    SplitPlan split_plan(int64_t a0, int64_t b0, const char* no_split);
    bool read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e);

    QfnEngine& rt_;
    basalt::core::SessionState* view;
    const int64_t* ids;
    int64_t last;
    std::function<void(int64_t)> progress_;
    double loan_layout_ms = 0.0;
    QfnEngine::Observation return_work_;
    bool delta_ = false, final_text_ = false;
    bool return_prompt(std::string& e);
    int64_t begin_ = 0, end_ = 0, span_end_ = 0, rounds_ = 0;
    int slot_ = 0;
    int64_t suffix_start_ = 0;
    bool keep_tail() const;
    bool covers(int64_t start, int64_t end) const;
    double tail_ms() const;
};

}  // namespace basalt::models::qwen4exp::serve
