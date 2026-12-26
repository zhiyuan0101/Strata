// engine/src/glimmer/tests/test_glimmer_conv_cache.cpp
// Pure-host unit tests for GlimmerConvCache and prompt-end SWA checkpoint recovery.

#include "../glimmer_conv_cache.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::glimmer;

static std::vector<int32_t> make_seq(int seed, int len) {
    std::vector<int32_t> v(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        v[static_cast<size_t>(i)] = seed * 100000 + i;
    }
    return v;
}

int main() {
    // 1. should_park_live distinguishes thinking-stripped follow-up vs conversation switch
    {
        GlimmerConvCache cache;
        cache.configure(/*budget_mib=*/1024, /*min_toks=*/1024);
        assert(cache.enabled());
        // Short conversation (< min_tokens) is not parked
        assert(!cache.should_park_live(500, 400, 0));
        // Same conversation follow-up (matched full prompt_len despite stripped thinking)
        assert(!cache.should_park_live(51000, 50000, 50000));
        assert(!cache.should_park_live(51000, 50000, 49800));
        // Genuine switch to a different conversation
        assert(cache.should_park_live(51000, 50000, 20));
        assert(cache.should_park_live(51000, 50000, 0));
    }

    // 2. Prompt-end SWA checkpoint recovers full prefix after long thinking turn rolls SWA ring
    {
        const int sw_win = 2048;
        const int ring_cap = 2304;
        // Turn 1: prompt=10000, generated=1500 thinking tokens -> saved_len=11500
        auto conv_a = make_seq(1, 11500);
        const int64_t rolled_oldest = 11500 - ring_cap; // 9196
        const int64_t ckpt_oldest = 10000 - ring_cap;   // 7696

        // Turn 2: strips thinking, matches 10000 tokens + 100 new user tokens
        auto turn2 = make_seq(1, 10000);
        for (int i = 0; i < 100; ++i) turn2.push_back(990000 + i);

        // Without SWA checkpoint, rolled ring rejects (10000 + 1 - 2048 = 7953 < 9196)
        int plain_match = match_target_prefix_ids(conv_a, turn2, true, nullptr, sw_win, ring_cap, rolled_oldest);
        assert(plain_match == 0);

        // With prompt-end SWA checkpoint (oldest = 7696 <= 7953), full 10000-token prefix is recovered!
        GlimmerSwaCheckpoint ckpt;
        ckpt.len = 10000;
        ckpt.swa_rows_saved = ring_cap;
        ckpt.target_swa_oldest = ckpt_oldest;
        ckpt.swa_kv.resize(1024, 1);

        int ckpt_match = GlimmerConvCache::match_prompt_swa_ckpt(
            conv_a, ckpt, turn2, true, nullptr, sw_win, ring_cap);
        assert(ckpt_match == 10000);

        // Also works inside a parked conversation!
        GlimmerConvCache cache;
        cache.configure(64, 1024);
        ParkedGlimmerConversation parked;
        parked.tokens = conv_a;
        parked.saved_len = 11500;
        parked.prompt_len = 10000;
        parked.target_swa_oldest = rolled_oldest;
        parked.global_kv.resize(4096, 2);
        parked.swa_kv.resize(1024, 3);
        parked.prompt_swa_ckpt = ckpt;
        cache.insert(std::move(parked));

        ConvCacheMatch m = cache.find_best_match(turn2, true, nullptr, sw_win, ring_cap);
        assert(m.index == 0);
        assert(m.matched_tokens == 10000);
        assert(m.use_prompt_swa_ckpt == true);
    }

    // 3. LRU eviction respects protected_idx and updates index when earlier entries are evicted
    {
        GlimmerConvCache cache;
        cache.configure(/*budget_mib=*/2, /*min_toks=*/64); // 2 MiB budget

        auto make_entry = [](int seed, size_t payload_bytes) {
            ParkedGlimmerConversation e;
            e.tokens = make_seq(seed, 512);
            e.saved_len = 512;
            e.prompt_len = 500;
            e.global_kv.resize(payload_bytes, static_cast<uint8_t>(seed));
            return e;
        };

        cache.insert(make_entry(1, 900 * 1024)); // idx 0 (oldest)
        cache.insert(make_entry(2, 900 * 1024)); // idx 1 (newer)
        assert(cache.entries.size() == 2);

        // Protect idx 1 while making room for 900 KiB -> must evict idx 0 and shift protected_idx 1 -> 0
        int prot = 1;
        assert(cache.make_room(900 * 1024, prot));
        assert(prot == 0);
        assert(cache.entries.size() == 1);
        assert(cache.entries[0].tokens[0] == 200000);
        assert(cache.evictions == 1);

        // Entry larger than total budget is cleanly rejected
        assert(!cache.make_room(3 * 1024 * 1024, prot));
    }

    // 4. Superseding older snapshot of the same conversation
    {
        GlimmerConvCache cache;
        cache.configure(64, 64);

        ParkedGlimmerConversation old_turn;
        old_turn.tokens = make_seq(7, 2000);
        old_turn.saved_len = 2000;
        old_turn.prompt_len = 1800;
        old_turn.global_kv.resize(1024);
        cache.insert(std::move(old_turn));

        auto newer_tokens = make_seq(7, 2500);
        int prot = -1;
        int dropped = cache.drop_superseded(newer_tokens, 2300, prot);
        assert(dropped == 1);
        assert(cache.entries.empty());
    }

    std::printf("test_glimmer_conv_cache: ALL PASSED\n");
    return 0;
}
