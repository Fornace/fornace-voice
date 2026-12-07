#pragma once

#include "fornace_voice.h"

#include <cstddef>
#include <vector>

// Lockstep multi-clause streaming on CPU: runs up to 4 independent scheduled clauses
// together through batched prefill, batched Q8 Lm, batched Q8 MeanFlow, and batched
// Q8 Aggregator while streaming clause 0 live and preserving exact seeds, conditioning,
// ordered callbacks, GrainBridge fade/limiter/pause post-processing, and cancellation.
// Returns 1 on success, 0 on error, -1 if caller should fall back to sequential loop.
int fv_synthesize_clauses_lockstep_stream(
    fv_engine_t* eng,
    const std::vector<fv_request_t>& clause_reqs,
    const std::vector<int>& pause_after_ms,
    int emit_ticks,
    fv_pcm_chunk_cb_t cb,
    void* user,
    fv_result_t* out_summary,
    char* err_buf,
    size_t err_cap);
