#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/policy.h"

namespace poker::mccfr {

struct BatchedTraversalConfig {
    std::size_t target_batch_size{1024};
    std::size_t chunk_limit{1024};
    std::size_t num_threads{1};
    double memory_watermark{0.75};
    double max_queue_wait_ms{2.0};
    int max_subtree_depth{4};
    std::size_t max_queue_depth{0};
    std::size_t min_queue_depth{0};
    double scheduler_tick_ms{1.0};
    double cpu_target_util{0.85};
    std::size_t reduction_threshold{0};
    std::uint64_t seed_base{0};
    std::uint64_t seed_stride{1};
};

struct PlayerDelta {
    int player{0};
    double best_response_value{0.0};
    double on_policy_value{0.0};
    double delta{0.0};
};

struct BatchedTraversalResult {
    double exploitability{0.0};
    std::vector<PlayerDelta> player_deltas;
    std::unordered_map<int, std::unordered_map<std::string, open_spiel::Action>>
        best_response_actions;
    std::unordered_map<int, std::unordered_map<std::string, double>>
        counterfactual_reach;
    std::unordered_map<int, std::unordered_map<std::string, double>>
        best_response_action_values;
    std::unordered_map<int, std::unordered_map<std::string, open_spiel::ActionsAndProbs>>
        cached_policies;
    struct Telemetry {
        double queue_depth_mean{0.0};
        double queue_depth_p95{0.0};
        double batch_bytes_mean{0.0};
        double batch_bytes_p95{0.0};
        std::size_t batches_enqueued{0};
        std::size_t batches_dequeued{0};
        std::size_t queue_samples{0};
        std::unordered_map<std::string, std::size_t> street_mix;
        std::size_t worker_flushes{0};
        std::size_t throttle_events{0};
        std::size_t backpressure_events{0};
        double cpu_util_mean{0.0};
        double cpu_util_p95{0.0};
        std::size_t infosets_processed{0};
        double infosets_per_sec{0.0};
        double wall_time_sec{0.0};
        double worker_util_mean{0.0};
        double worker_util_p95{0.0};
        std::unordered_map<std::string, std::size_t> queue_depth_hist;
        double reduction_ms_mean{0.0};
        double reduction_ms_p95{0.0};
        double peak_rss_mb{0.0};
        std::uint64_t seed_base{0};
        std::uint64_t seed_stride{1};
        std::uint64_t seed_checksum{0};
        std::unordered_map<int, std::uint64_t> player_seed_checksums;
        std::size_t worker_timeout_events{0};
        double worker_idle_ms{0.0};
        double worker_active_ms{0.0};
        std::size_t worker_idle_polls{0};
        std::size_t worker_processed_batches{0};
        std::size_t worker_processed_tasks{0};
    } telemetry;
};

struct BucketDeduper {
    virtual ~BucketDeduper() = default;
    virtual bool ShouldSkip(const open_spiel::State& state, int player,
                            const std::string& street) const = 0;
};

BatchedTraversalResult ComputeBatchedBestResponse(
    const open_spiel::Game& game, const open_spiel::Policy& policy,
    const BatchedTraversalConfig& config,
    struct BucketDeduper* bucket_deduper = nullptr);

}  // namespace poker::mccfr
