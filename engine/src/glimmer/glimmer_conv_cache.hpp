#pragma once
// engine/src/glimmer/glimmer_conv_cache.hpp - Pure-CPU Host-RAM LRU Conversation Cache
// and Prompt-End SWA Ring Checkpoint manager for Muse-Glimmer 1.5 (`strata-glimmer`).
//
// Solves two major multi-turn / multi-session re-prefill bottlenecks on 12-24 GiB GPUs:
//   1. Multi-conversation switching: parks full live KV state (13 global layers + 39 SWA ring layers
//      + optional DFlash-2 draft ring) in Host RAM when switching away from a conversation, and
//      restores it over PCIe (~50-100 ms for 200K q4_1) when switching back.
//   2. Long thinking-turn SWA recovery: captures a lightweight (~88 MiB) SWA ring snapshot right at
//      the end of prompt prefill so that if decode generates >256 reasoning tokens (rolling the live
//      SWA ring past prompt_end - 2048) and the next turn strips <think>...</think>, the engine can
//      restore the SWA ring in ~5 ms while reusing the untouched linear global KV already in VRAM!
//
// Zero GPU runtime dependencies; all device<->host memcpy calls live in the backend engine.

#include "glimmer_protocol.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <vector>

namespace strata::glimmer {

struct GlimmerSwaCheckpoint {
    int len = 0;                     // prompt token count covered at snapshot time
    int swa_rows_saved = 0;          // min(len, target_swa_alloc_cap)
    int64_t target_swa_oldest = 0;   // SWA ring lower bound at snapshot time
    std::vector<uint8_t> swa_kv;     // 39 SWA layers: [K[0..swa_rows_saved), V[0..swa_rows_saved)] per layer

    void clear() noexcept {
        len = 0;
        swa_rows_saved = 0;
        target_swa_oldest = 0;
        swa_kv.clear();
        swa_kv.shrink_to_fit();
    }

    bool valid() const noexcept {
        return len > 0 && swa_rows_saved > 0 && !swa_kv.empty();
    }

    size_t bytes() const noexcept {
        return swa_kv.size();
    }
};

struct ParkedGlimmerConversation {
    std::vector<int32_t> tokens;     // full token sequence (or multimodal expanded_ids) covered by global_kv
    int saved_len = 0;               // == tokens.size()
    int prompt_len = 0;              // token count at end of prompt before decode (for supersede/switch checks)
    int swa_rows_saved = 0;          // min(saved_len, target_swa_alloc_cap)
    int draft_rows_saved = 0;        // min(saved_len, draft_kv_alloc_cap) when draft_kv is non-empty
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    std::vector<uint8_t> global_kv;  // 13 global layers: per layer [K[0..saved_len), V[0..saved_len)]
    std::vector<uint8_t> swa_kv;     // 39 SWA layers at end of turn
    std::vector<uint8_t> draft_kv;   // DFlash-2 draft KV ring at end of turn (optional)

    // Optional prompt-end SWA checkpoint when decode rolled target_swa_oldest past prompt_len - sw_win.
    GlimmerSwaCheckpoint prompt_swa_ckpt;

    uint64_t last_used = 0;

    size_t total_bytes() const noexcept {
        return global_kv.size() + swa_kv.size() + draft_kv.size() +
               prompt_swa_ckpt.bytes() + tokens.size() * sizeof(int32_t);
    }
};

struct ConvCacheMatch {
    int index = -1;                  // index into GlimmerConvCache::entries, or -1 if none
    int matched_tokens = 0;          // prefix length reusable from this entry
    bool use_prompt_swa_ckpt = false; // true if restoring entry.prompt_swa_ckpt instead of entry.swa_kv
};

class GlimmerConvCache {
public:
    size_t budget_bytes = 0;
    int min_tokens = 1024;
    uint64_t lru_clock = 0;
    uint64_t evictions = 0;
    uint64_t parks = 0;
    uint64_t restores = 0;
    std::vector<ParkedGlimmerConversation> entries;

    void configure(int budget_mib, int min_toks) noexcept {
        budget_bytes = (budget_mib > 0) ? (static_cast<size_t>(budget_mib) * (1024ull * 1024ull)) : 0ull;
        min_tokens = std::max(0, min_toks);
        entries.clear();
        lru_clock = 0;
        evictions = 0;
        parks = 0;
        restores = 0;
    }

    bool enabled() const noexcept {
        return budget_bytes > 0;
    }

    size_t used_bytes() const noexcept {
        size_t total = 0;
        for (const auto& e : entries) total += e.total_bytes();
        return total;
    }

    // Decide whether the outgoing live conversation is genuinely being switched away from
    // (as opposed to continuing the same conversation turn, possibly with <think> stripped).
    bool should_park_live(int live_len, int live_prompt_len, int live_match) const noexcept {
        if (!enabled() || live_len < min_tokens) return false;
        if (live_match <= 0) return true;
        // Continuing the same conversation (matching at least the prior prompt length, or within
        // a small trailing delta) does not need parking.
        const int keep_floor = (live_prompt_len > 0)
                                   ? std::min(live_prompt_len, live_len)
                                   : live_len;
        const int slack = std::max(256, min_tokens / 2);
        return live_match + slack < keep_floor;
    }

    // Check if an incoming prompt matches a live prompt-end SWA checkpoint better than the rolled live SWA ring.
    static int match_prompt_swa_ckpt(const std::vector<int32_t>& live_tokens,
                                     const GlimmerSwaCheckpoint& ckpt,
                                     const std::vector<int32_t>& next_ids,
                                     bool allow_reuse,
                                     const std::function<int(int)>& clamp_fn,
                                     int target_sw_win,
                                     int target_swa_ring_cap) noexcept {
        if (!allow_reuse || !ckpt.valid() || live_tokens.empty() || next_ids.size() <= 1u) return 0;
        const int max_len = std::min(ckpt.len, static_cast<int>(live_tokens.size()));
        if (max_len <= 0) return 0;
        const int lim = std::min(static_cast<int>(next_ids.size() - 1u), max_len);
        int matched = 0;
        while (matched < lim &&
               live_tokens[static_cast<size_t>(matched)] == next_ids[static_cast<size_t>(matched)]) {
            ++matched;
        }
        if (clamp_fn) matched = std::clamp(clamp_fn(matched), 0, lim);
        if (matched > 0 && target_swa_ring_cap > 0 && ckpt.target_swa_oldest > 0) {
            const int64_t earliest = std::max<int64_t>(
                0, static_cast<int64_t>(matched) + 1 - static_cast<int64_t>(target_sw_win));
            if (earliest < ckpt.target_swa_oldest) return 0;
        }
        return matched;
    }

    // Find the parked entry yielding the longest valid reusable prefix for `next_ids`.
    ConvCacheMatch find_best_match(const std::vector<int32_t>& next_ids,
                                   bool allow_reuse,
                                   const std::function<int(int)>& clamp_fn,
                                   int target_sw_win,
                                   int target_swa_ring_cap) const noexcept {
        ConvCacheMatch best;
        if (!enabled() || !allow_reuse || entries.empty() || next_ids.size() <= 1u) return best;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            int m_end = match_target_prefix_ids(
                e.tokens, next_ids, true, clamp_fn,
                target_sw_win, target_swa_ring_cap, e.target_swa_oldest);
            int m_ckpt = 0;
            if (e.prompt_swa_ckpt.valid()) {
                m_ckpt = match_prompt_swa_ckpt(
                    e.tokens, e.prompt_swa_ckpt, next_ids, true, clamp_fn,
                    target_sw_win, target_swa_ring_cap);
            }
            const bool pick_ckpt = (m_ckpt > m_end);
            const int m = pick_ckpt ? m_ckpt : m_end;
            if (m > best.matched_tokens) {
                best.index = static_cast<int>(i);
                best.matched_tokens = m;
                best.use_prompt_swa_ckpt = pick_ckpt;
            }
        }
        return best;
    }

    // Check if an identical or strictly longer snapshot already covers `tokens` (skip redundant park).
    bool already_covered_by_parked(const std::vector<int32_t>& tokens, int64_t swa_oldest) const noexcept {
        if (tokens.empty()) return true;
        for (const auto& e : entries) {
            if (e.tokens.size() == tokens.size() && e.target_swa_oldest == swa_oldest &&
                e.tokens == tokens) {
                return true;
            }
        }
        return false;
    }

    // Drop superseded older snapshots of the same conversation (strict prefixes or same prompt base).
    // Returns number of dropped entries; updates `protected_idx` if entries shift.
    int drop_superseded(const std::vector<int32_t>& new_tokens, int new_prompt_len,
                        int& protected_idx) {
        int dropped = 0;
        const int new_base = std::max(0, std::min(new_prompt_len, static_cast<int>(new_tokens.size())));
        for (size_t i = 0; i < entries.size();) {
            if (static_cast<int>(i) == protected_idx) {
                ++i;
                continue;
            }
            const auto& old = entries[i];
            const int old_base = std::max(0, std::min(old.prompt_len, static_cast<int>(old.tokens.size())));
            const int cmp_len = std::min(old_base, new_base);
            bool supersede = false;
            // Old snapshot is a shorter turn of the same conversation (shares full prior prompt base)
            if (cmp_len >= std::max(64, min_tokens / 2) && old.saved_len <= static_cast<int>(new_tokens.size())) {
                if (std::equal(old.tokens.begin(), old.tokens.begin() + cmp_len, new_tokens.begin())) {
                    supersede = true;
                }
            }
            if (supersede) {
                entries.erase(entries.begin() + static_cast<ptrdiff_t>(i));
                if (protected_idx > static_cast<int>(i)) --protected_idx;
                ++dropped;
            } else {
                ++i;
            }
        }
        return dropped;
    }

    // Make room in `budget_bytes` for `need_bytes`, evicting LRU entries other than `protected_idx`.
    // Returns true if enough room is available (updates `protected_idx` if entries shift).
    bool make_room(size_t need_bytes, int& protected_idx) {
        if (!enabled() || need_bytes > budget_bytes) return false;
        while (used_bytes() + need_bytes > budget_bytes) {
            int victim = -1;
            uint64_t oldest_lru = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < entries.size(); ++i) {
                if (static_cast<int>(i) == protected_idx) continue;
                if (entries[i].last_used < oldest_lru) {
                    oldest_lru = entries[i].last_used;
                    victim = static_cast<int>(i);
                }
            }
            if (victim < 0) return false;
            entries.erase(entries.begin() + victim);
            if (protected_idx > victim) --protected_idx;
            ++evictions;
        }
        return true;
    }

    // Insert a fully populated entry (caller already ran drop_superseded + make_room).
    void insert(ParkedGlimmerConversation&& entry) {
        entry.last_used = ++lru_clock;
        entries.push_back(std::move(entry));
        ++parks;
    }

    void touch(int idx) noexcept {
        if (idx >= 0 && static_cast<size_t>(idx) < entries.size()) {
            entries[static_cast<size_t>(idx)].last_used = ++lru_clock;
            ++restores;
        }
    }
};

} // namespace strata::glimmer
