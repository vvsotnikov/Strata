// DeepSeek CPU expert scheduling, adapted from Strata's per-expert dependency pass (edef565b9).
#pragma once

#include "ds4_pool.hpp"

#include <array>
#include <cassert>

namespace strata::ds4 {

// Pool claims rows in order. Every gate/up job is claimed before a down job can wait,
// and gate/up never waits. The last gate/up job also quantizes its entry's intermediate.
template <size_t Capacity, typename GateUp, typename Quant, typename Down>
void run_iq_dependencies(Pool& pool, int entries, int gate_rows, int down_rows,
                         const GateUp& gate_up, const Quant& quant, const Down& down) {
    assert(entries >= 0 && (size_t) entries <= Capacity);
    struct alignas(64) Entry {
        std::atomic<int> gate_left;
    };
    std::array<Entry, Capacity> state;
    for (int e = 0; e < entries; ++e)
        state[(size_t) e].gate_left.store(gate_rows, std::memory_order_relaxed);

    const int n_gate = entries * gate_rows;
    pool.run(n_gate + entries * down_rows, [&](int job) {
        if (job < n_gate) {
            const int e = job / gate_rows;
            auto& left = state[(size_t) e].gate_left;
            gate_up(job);
            // The last decrement acquires the earlier writers before reading their rows.
            if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                quant(e);
                left.store(-1, std::memory_order_release);
            }
            return;
        }
        const int j = job - n_gate;
        const auto& left = state[(size_t) (j / down_rows)].gate_left;
        while (left.load(std::memory_order_acquire) != -1) cpu_relax();
        down(j);
    });
}

}  // namespace strata::ds4
