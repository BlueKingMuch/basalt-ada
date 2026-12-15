#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/options.hpp"
#include "program/cli/arguments.hpp"

#include <cstdio>
#include <vector>

using basalt::program::CommonOptions;

static bool parse(CommonOptions& o, std::vector<std::string> flags) {
    std::vector<std::string> args{"basalt", "--serve", "--model", "data/m.basalt"};
    args.insert(args.end(), flags.begin(), flags.end());
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    return !basalt::program::cli::parse_options((int) argv.size(), argv.data(), o, nullptr);
}

#define CHECK(c) do { if (!(c)) { std::printf("failed at %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main() {
    using Eviction = CommonOptions::ConversationEviction;
    CommonOptions old, one, two, three, custom;
    CHECK(parse(old, {"--conversation-cache-mib", "9", "--kv-ssd-path", "vol"}));
    CHECK(!old.kv_cache_tiers && old.conversation_cache_slots == 4 && old.conversation_cache_mib == 9 &&
          old.kv_ssd_path == "vol" && !old.kv_ssd_auto && old.conversation_cache_eviction == Eviction::Lru);
    CHECK(parse(one, {"--kv-cache-tiers", "1", "--conversation-cache-mib", "10", "--kv-ssd-path", "vol",
                      "--conversation-cache-disk-mib", "12"}));
    CHECK(!one.conversation_cache_mib && !one.conversation_cache_slots && !one.conversation_cache_disk_mib &&
          !one.prompt_cache && one.kv_ssd_path.empty());
    CHECK(parse(two, {"--kv-ssd-path", "vol", "--kv-cache-tiers", "2"}));
    CHECK(two.conversation_cache_auto && two.conversation_slots_auto && two.prompt_cache && two.kv_ssd_path.empty() &&
          two.conversation_cache_eviction == Eviction::Value);
    CHECK(parse(three, {"--kv-cache-tiers", "3"}));
    CHECK(three.kv_ssd_auto && three.kv_ssd_path == "data/kv-ssd" && three.conversation_cache_auto &&
          three.conversation_slots_auto && three.conversation_cache_eviction == Eviction::Value);
    CHECK(parse(custom, {"--conversation-cache-eviction", "lru", "--kv-cache-tiers", "3", "--kv-ssd-gb", "0",
                         "--kv-ssd-path", "vol", "--conversation-cache-slots", "7", "--conversation-cache-mib", "32"}));
    CHECK(!custom.kv_ssd_auto && custom.kv_ssd_path == "vol" && !custom.conversation_cache_auto &&
          !custom.conversation_slots_auto && custom.conversation_cache_slots == 7 &&
          custom.conversation_cache_mib == 32 && custom.conversation_cache_eviction == Eviction::Lru);
    for (const auto* v : {"", "0", "4", "-1", "3.0", "2x"}) {
        CommonOptions bad;
        CHECK(!parse(bad, {"--kv-cache-tiers", v}));
    }
    for (const auto* flag : {"--prompt-cache", "--conversation-cache-mib", "--conversation-cache-slots", "--checkpoint-pool-mib"}) {
        CommonOptions bad;
        CHECK(!parse(bad, {flag, "0", "--kv-cache-tiers", "2"}));
    }

    using namespace basalt::core;
    constexpr size_t budget = 32 * sizeof(int32_t);
    ConversationCache ram(budget, budget / sizeof(int32_t), true, true);
    for (int i = 0; i < 32; ++i) {
        SavedConversation image;
        image.live.ids.push_back(i);
        ram.put_slot(std::move(image), 1);
    }
    CHECK(ram.size() == 32 && ram.bytes() == budget);
    SavedConversation next;
    next.live.ids.resize(16);
    ram.put_slot(std::move(next), 32);
    CHECK(ram.size() == 17 && ram.bytes() == budget && ram.evictions() == 16);
    ConversationCache off(0, 0, false, true);
    off.put_slot(ram.take(0), 32);
    CHECK(!off.bytes() && !off.size() && !off.admits_slot(1));
    return 0;
}
