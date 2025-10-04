#include "poker/mccfr/batched_traversal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/resource.h>

#include "open_spiel/algorithms/best_response.h"
#include "open_spiel/algorithms/expected_returns.h"
#include "open_spiel/algorithms/history_tree.h"
#include "open_spiel/policy.h"

namespace poker::mccfr {

namespace {

constexpr std::uint64_t kFnvOffsetBasis = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr double kBestResponseTieTol = 1e-9;

std::uint64_t StableHash(std::string_view value) {
    std::uint64_t hash = kFnvOffsetBasis;
    for (unsigned char ch : value) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= kFnvPrime;
    }
    return hash;
}

std::uint64_t StableHash(std::uint64_t value) {
    std::uint64_t hash = kFnvOffsetBasis;
    for (int i = 0; i < 8; ++i) {
        unsigned char byte = static_cast<unsigned char>((value >> (i * 8)) & 0xFFULL);
        hash ^= static_cast<std::uint64_t>(byte);
        hash *= kFnvPrime;
    }
    return hash;
}

std::uint64_t CombineSeed(std::uint64_t seed_base, std::uint64_t seed_stride,
                          std::uint64_t player, std::uint64_t fingerprint,
                          std::uint64_t depth) {
    std::uint64_t hash = kFnvOffsetBasis;
    hash ^= seed_base;
    hash *= kFnvPrime;
    hash ^= seed_stride;
    hash *= kFnvPrime;
    hash ^= player;
    hash *= kFnvPrime;
    hash ^= fingerprint;
    hash *= kFnvPrime;
    hash ^= depth;
    hash *= kFnvPrime;
    return hash;
}

std::uint64_t ComputeFingerprint(const open_spiel::State& state, int player) {
    std::string history = state.HistoryString();
    if (!history.empty()) {
        return StableHash(history);
    }
    if (player >= 0) {
        std::string info = state.InformationStateString(player);
        if (!info.empty()) {
            return StableHash(info);
        }
        std::string observation = state.ObservationString(player);
        if (!observation.empty()) {
            return StableHash(observation);
        }
    }
    std::string repr = state.ToString();
    if (!repr.empty()) {
        return StableHash(repr);
    }
    return StableHash(static_cast<std::uint64_t>(state.MoveNumber()));
}

struct TraversalTask {
    int player;
    std::unique_ptr<open_spiel::State> state;
    double reach_prob;
    int depth;
    std::string street;
    std::uint64_t fingerprint{0};
};

struct TraversalBatch {
    std::string street;
    std::vector<TraversalTask> tasks;
    std::size_t approx_bytes{0};
};

class SchedulerMetrics {
public:
    void SnapshotQueueDepth(std::size_t depth) {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_depth_samples_.push_back(static_cast<double>(depth));
        queue_depth_histogram_[depth]++;
    }

    void RecordBatchEnqueue() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++batches_enqueued_;
    }

    void RecordBatchDequeued(const std::string& street, std::size_t task_count,
                             std::size_t approx_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++batches_dequeued_;
        batch_bytes_samples_.push_back(static_cast<double>(approx_bytes));
        street_mix_[street] += task_count;
        infosets_processed_ += task_count;
    }

    void RecordFlush(double duration_ms) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++worker_flushes_;
        if (duration_ms > 0.0) {
            reduction_ms_samples_.push_back(duration_ms);
        }
    }

    void RecordCpuSample(double util) {
        std::lock_guard<std::mutex> lock(mutex_);
        cpu_util_samples_.push_back(util);
    }

    void RecordWorkerSample(double util) {
        std::lock_guard<std::mutex> lock(mutex_);
        worker_util_samples_.push_back(util);
    }

    void RecordWorkerTimeout(double wait_ms) {
        if (wait_ms < 0.0) {
            wait_ms = 0.0;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ++worker_timeout_events_;
        worker_idle_ms_ += wait_ms;
    }

    void RecordWorkerProcessing(std::size_t tasks, double wall_ms) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (wall_ms < 0.0) {
            wall_ms = 0.0;
        }
        ++worker_processed_batches_;
        worker_processed_tasks_ += tasks;
        worker_active_ms_ += wall_ms;
    }

    void RecordThrottle(double util) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++throttle_events_;
        cpu_util_samples_.push_back(util);
    }

    void RecordBackpressure() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++backpressure_events_;
    }

    BatchedTraversalResult::Telemetry BuildTelemetry() const {
        std::lock_guard<std::mutex> lock(mutex_);
        BatchedTraversalResult::Telemetry telemetry;
        telemetry.queue_depth_mean = ComputeMean(queue_depth_samples_);
        telemetry.queue_depth_p95 = ComputePercentile(queue_depth_samples_, 0.95);
        telemetry.batch_bytes_mean = ComputeMean(batch_bytes_samples_);
        telemetry.batch_bytes_p95 = ComputePercentile(batch_bytes_samples_, 0.95);
        telemetry.batches_enqueued = batches_enqueued_;
        telemetry.batches_dequeued = batches_dequeued_;
        telemetry.queue_samples = queue_depth_samples_.size();
        telemetry.street_mix = street_mix_;
        const double worker_mean = ComputeMean(worker_util_samples_);
        const double worker_p95 =
            ComputePercentile(worker_util_samples_, 0.95);
        double cpu_mean = ComputeMean(cpu_util_samples_);
        double cpu_p95 = ComputePercentile(cpu_util_samples_, 0.95);
        if (cpu_util_samples_.empty() && !worker_util_samples_.empty()) {
            cpu_mean = worker_mean;
            cpu_p95 = worker_p95;
        }
        telemetry.worker_flushes = worker_flushes_;
        telemetry.throttle_events = throttle_events_;
        telemetry.backpressure_events = backpressure_events_;
        telemetry.cpu_util_mean = cpu_mean;
        telemetry.cpu_util_p95 = cpu_p95;
        telemetry.infosets_processed = infosets_processed_;
        telemetry.worker_util_mean =
            worker_util_samples_.empty() ? telemetry.cpu_util_mean : worker_mean;
        telemetry.worker_util_p95 =
            worker_util_samples_.empty() ? telemetry.cpu_util_p95 : worker_p95;
        const double total_worker_ms = worker_active_ms_ + worker_idle_ms_;
        if (total_worker_ms > 0.0) {
            const double ratio = std::clamp(worker_active_ms_ / total_worker_ms, 0.0, 1.0);
            telemetry.worker_util_mean = ratio;
        }
        telemetry.reduction_ms_mean =
            ComputeMean(reduction_ms_samples_);
        telemetry.reduction_ms_p95 =
            ComputePercentile(reduction_ms_samples_, 0.95);
        std::unordered_map<std::string, std::size_t> hist;
        for (const auto& [depth, count] : queue_depth_histogram_) {
            hist[std::to_string(depth)] = count;
        }
        telemetry.queue_depth_hist = std::move(hist);
        telemetry.worker_timeout_events = worker_timeout_events_;
        telemetry.worker_idle_ms = worker_idle_ms_;
        telemetry.worker_active_ms = worker_active_ms_;
        telemetry.worker_idle_polls = worker_timeout_events_;
        telemetry.worker_processed_batches = worker_processed_batches_;
        telemetry.worker_processed_tasks = worker_processed_tasks_;
        return telemetry;
    }

private:
    static double ComputeMean(const std::vector<double>& samples) {
        if (samples.empty()) {
            return 0.0;
        }
        const double sum =
            std::accumulate(samples.begin(), samples.end(), 0.0);
        return sum / static_cast<double>(samples.size());
    }

    static double ComputePercentile(std::vector<double> samples, double pct) {
        if (samples.empty()) {
            return 0.0;
        }
        std::sort(samples.begin(), samples.end());
        const double position = pct * static_cast<double>(samples.size() - 1);
        const std::size_t index = static_cast<std::size_t>(std::min<double>(
            static_cast<double>(samples.size() - 1), std::ceil(position)));
        return samples[index];
    }

    mutable std::mutex mutex_;
    std::vector<double> queue_depth_samples_;
    std::vector<double> batch_bytes_samples_;
    std::vector<double> cpu_util_samples_;
    std::vector<double> worker_util_samples_;
    std::unordered_map<std::string, std::size_t> street_mix_;
    std::size_t batches_enqueued_{0};
    std::size_t batches_dequeued_{0};
    std::size_t worker_flushes_{0};
    std::size_t throttle_events_{0};
    std::size_t backpressure_events_{0};
    std::unordered_map<std::size_t, std::size_t> queue_depth_histogram_;
    std::vector<double> reduction_ms_samples_;
    std::size_t infosets_processed_{0};
    std::size_t worker_timeout_events_{0};
    double worker_idle_ms_{0.0};
    double worker_active_ms_{0.0};
    std::size_t worker_processed_batches_{0};
    std::size_t worker_processed_tasks_{0};
};
double SampleCpuMs() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    const double user_ms =
        usage.ru_utime.tv_sec * 1000.0 + usage.ru_utime.tv_usec / 1000.0;
    const double sys_ms =
        usage.ru_stime.tv_sec * 1000.0 + usage.ru_stime.tv_usec / 1000.0;
    return user_ms + sys_ms;
}

double SamplePeakRssMb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    const double rss_bytes = static_cast<double>(usage.ru_maxrss);
    return rss_bytes / (1024.0 * 1024.0);
#else
    const double rss_kb = static_cast<double>(usage.ru_maxrss);
    return rss_kb / 1024.0;
#endif
}

double SampleThreadCpuMs() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        const double sec_ms = static_cast<double>(ts.tv_sec) * 1000.0;
        const double nsec_ms = static_cast<double>(ts.tv_nsec) / 1'000'000.0;
        return sec_ms + nsec_ms;
    }
#endif
    return -1.0;
}

class CpuThrottler {
public:
    CpuThrottler(double target_util, double tick_ms, std::size_t threads,
                 SchedulerMetrics* metrics)
        : target_util_(std::clamp(target_util, 0.0, 1.0)),
          tick_ms_(tick_ms <= 0.0 ? 1.0 : tick_ms),
          threads_(threads == 0 ? 1 : threads),
          metrics_(metrics),
          last_cpu_ms_(SampleCpuMs()),
          last_wall_(std::chrono::steady_clock::now()),
          util_ema_(target_util_),
          headroom_((threads_ > 1) ? 0.05 : 0.1) {}

    bool MaybeThrottle() {
        const auto now = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(now - last_wall_).count();
        if (wall_ms <= 0.0) {
            return false;
        }
        const double cpu_ms = SampleCpuMs();
        double util = 0.0;
        const double cpu_delta = cpu_ms - last_cpu_ms_;
        if (cpu_delta > 0.0) {
            util = cpu_delta / (wall_ms * static_cast<double>(threads_));
        }
        util = std::clamp(util, 0.0, 1.0);
        last_cpu_ms_ = cpu_ms;
        last_wall_ = now;
        util_ema_ = 0.2 * util + 0.8 * util_ema_;
        if (metrics_ != nullptr) {
            metrics_->RecordCpuSample(util_ema_);
        }
        const double effective_target =
            std::min(0.99, target_util_ + headroom_);
        if (util_ema_ > effective_target) {
            if (metrics_ != nullptr) {
                metrics_->RecordThrottle(util_ema_);
            }
            if (tick_ms_ > 0.0) {
                std::this_thread::sleep_for(
                    std::chrono::duration<double, std::milli>(tick_ms_));
            }
            last_cpu_ms_ = SampleCpuMs();
            last_wall_ = std::chrono::steady_clock::now();
            return true;
        }
        return false;
    }

private:
    double target_util_;
    double tick_ms_;
    std::size_t threads_;
    SchedulerMetrics* metrics_;
    double last_cpu_ms_;
    std::chrono::steady_clock::time_point last_wall_;
    double util_ema_;
    double headroom_;
};

class TaskQueue {
public:
    enum class PopStatus {
        kOk,
        kTimeout,
        kShutdown,
    };

    TaskQueue(std::size_t capacity, SchedulerMetrics* metrics)
        : capacity_(capacity == 0 ? std::numeric_limits<std::size_t>::max() : capacity),
          metrics_(metrics) {}

    void Push(TraversalBatch batch) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!shutdown_ && queue_.size() >= capacity_) {
            if (metrics_ != nullptr) {
                metrics_->RecordBackpressure();
                metrics_->SnapshotQueueDepth(queue_.size());
            }
            not_full_cv_.wait(lock);
        }
        if (shutdown_) {
            return;
        }
        queue_.push_back(std::move(batch));
        if (metrics_ != nullptr) {
            metrics_->SnapshotQueueDepth(queue_.size());
            metrics_->RecordBatchEnqueue();
        }
        not_empty_cv_.notify_one();
    }

    PopStatus Pop(TraversalBatch* out, double max_wait_ms) {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto wait_duration =
            std::chrono::duration<double, std::milli>(max_wait_ms);
        while (queue_.empty() && !shutdown_) {
            if (max_wait_ms > 0.0) {
                if (not_empty_cv_.wait_for(lock, wait_duration) == std::cv_status::timeout) {
                    if (metrics_ != nullptr) {
                        metrics_->SnapshotQueueDepth(queue_.size());
                    }
                    return PopStatus::kTimeout;
                }
            } else {
                not_empty_cv_.wait(lock);
            }
        }
        if (queue_.empty()) {
            return shutdown_ ? PopStatus::kShutdown : PopStatus::kTimeout;
        }
        *out = std::move(queue_.front());
        queue_.pop_front();
        if (metrics_ != nullptr) {
            metrics_->SnapshotQueueDepth(queue_.size());
        }
        not_full_cv_.notify_one();
        return PopStatus::kOk;
    }

    void Shutdown() {
        std::lock_guard<std::mutex> lock(mutex_);
        shutdown_ = true;
        not_empty_cv_.notify_all();
        not_full_cv_.notify_all();
    }

    std::size_t Size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    std::size_t Capacity() const { return capacity_; }

private:
    std::size_t capacity_;
    std::deque<TraversalBatch> queue_;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_cv_;
    std::condition_variable not_full_cv_;
    bool shutdown_{false};
    SchedulerMetrics* metrics_{nullptr};
};

struct ActionStat {
    double value_sum{0.0};
    double weight_sum{0.0};
};

struct ThreadAccumulator {
    double best_response_value{0.0};
    std::unordered_map<std::string, double> counterfactual_reach;
    std::unordered_map<std::string,
                       std::unordered_map<open_spiel::Action, ActionStat>> action_stats;
    std::unordered_map<std::string, open_spiel::Action> best_response_actions;
    std::unordered_map<std::string, double> best_response_action_values;
    std::unordered_map<std::string, open_spiel::ActionsAndProbs> cached_policies;
    std::uint64_t seed_checksum{0};
};

void UpdateBestActionFromStats(const std::string& info_state,
                               const std::unordered_map<open_spiel::Action, ActionStat>& stats,
                               ThreadAccumulator& accumulator) {
    double best_avg = -std::numeric_limits<double>::infinity();
    open_spiel::Action best_action = open_spiel::kInvalidAction;
    for (const auto& [action, stat] : stats) {
        if (stat.weight_sum <= 0.0) {
            continue;
        }
        const double avg = stat.value_sum / stat.weight_sum;
        const bool better = avg > best_avg + kBestResponseTieTol;
        const bool tie = std::fabs(avg - best_avg) <= kBestResponseTieTol;
        if (better || (tie && (best_action == open_spiel::kInvalidAction ||
                               action < best_action))) {
            best_avg = avg;
            best_action = action;
        }
    }
    if (best_action == open_spiel::kInvalidAction) {
        if (!stats.empty()) {
            best_action = stats.begin()->first;
            best_avg = 0.0;
        } else {
            best_action = 0;
            best_avg = 0.0;
        }
    }
    accumulator.best_response_actions[info_state] = best_action;
    accumulator.best_response_action_values[info_state] = best_avg;
}

open_spiel::ActionsAndProbs ResolvePolicy(const open_spiel::Policy& policy,
                                          const open_spiel::State& state,
                                          open_spiel::Player player) {
    open_spiel::ActionsAndProbs mapping = policy.GetStatePolicy(state, player);
    if (!mapping.empty()) {
        return mapping;
    }
    const std::vector<open_spiel::Action> legal_actions =
        state.LegalActions(player);
    if (legal_actions.empty()) {
        return mapping;
    }
    const double prob = 1.0 / static_cast<double>(legal_actions.size());
    mapping.reserve(legal_actions.size());
    for (const auto action : legal_actions) {
        mapping.emplace_back(action, prob);
    }
    return mapping;
}

std::string CanonicaliseStreetToken(const std::string& text) {
    if (text.empty()) {
        return "unknown";
    }
    std::string lowered;
    lowered.reserve(text.size());
    for (char ch : text) {
        lowered.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lowered.find("preflop") != std::string::npos) {
        return "preflop";
    }
    if (lowered.find("flop") != std::string::npos) {
        return "flop";
    }
    if (lowered.find("turn") != std::string::npos) {
        return "turn";
    }
    if (lowered.find("river") != std::string::npos) {
        return "river";
    }
    if (lowered.find("street") != std::string::npos) {
        return lowered;
    }
    return "unknown";
}

std::string DetermineStreet(const open_spiel::State& state, int player) {
    if (player >= 0 && !state.IsChanceNode()) {
        std::string candidate =
            CanonicaliseStreetToken(state.InformationStateString(player));
        if (candidate != "unknown") {
            return candidate;
        }
        candidate = CanonicaliseStreetToken(state.ObservationString(player));
        if (candidate != "unknown") {
            return candidate;
        }
    }
    std::string candidate = CanonicaliseStreetToken(state.ToString());
    if (candidate != "unknown") {
        return candidate;
    }
    candidate = CanonicaliseStreetToken(state.HistoryString());
    if (candidate != "unknown") {
        return candidate;
    }
    return "depth_" + std::to_string(state.MoveNumber());
}

struct StreetBucket {
    std::vector<TraversalTask> tasks;
    std::unordered_map<std::uint64_t, std::size_t> index_by_fingerprint;
};

using StreetBuckets = std::unordered_map<std::string, StreetBucket>;

std::vector<TraversalBatch> BuildBatchesFromBuckets(
    std::vector<std::string> street_order, StreetBuckets& buckets,
    const BatchedTraversalConfig& config);

void DispatchBatches(std::vector<TraversalBatch>& batches, TaskQueue& queue,
                     SchedulerMetrics& metrics,
                     const BatchedTraversalConfig& config);

void TrackStreet(const std::string& street, std::vector<std::string>& order,
                 std::unordered_set<std::string>& seen) {
    if (seen.insert(street).second) {
        order.push_back(street);
    }
}

void FlushStreetBucket(const std::string& street, StreetBucket& bucket,
                       TaskQueue& queue, SchedulerMetrics& metrics,
                       const BatchedTraversalConfig& config) {
    if (bucket.tasks.empty()) {
        return;
    }
    std::vector<std::string> flush_order{street};
    StreetBuckets flush_map;
    StreetBucket& target = flush_map[street];
    target.tasks.swap(bucket.tasks);
    target.index_by_fingerprint.clear();
    std::vector<TraversalBatch> batches =
        BuildBatchesFromBuckets(std::move(flush_order), flush_map, config);
    DispatchBatches(batches, queue, metrics, config);
    bucket.index_by_fingerprint.clear();
}

void AddTaskToBucket(TraversalTask task, std::vector<std::string>& order,
                     std::unordered_set<std::string>& seen,
                     StreetBuckets& buckets, TaskQueue* queue,
                     SchedulerMetrics* metrics,
                     const BatchedTraversalConfig& config,
                     std::size_t flush_threshold) {
    TrackStreet(task.street, order, seen);
    StreetBucket& bucket = buckets[task.street];
    if (task.fingerprint != 0) {
        auto existing = bucket.index_by_fingerprint.find(task.fingerprint);
        if (existing != bucket.index_by_fingerprint.end()) {
            TraversalTask& existing_task = bucket.tasks[existing->second];
            existing_task.reach_prob += task.reach_prob;
            if (task.depth < existing_task.depth) {
                existing_task.depth = task.depth;
            }
            return;
        }
    }
    bucket.tasks.push_back(std::move(task));
    const TraversalTask& stored = bucket.tasks.back();
    if (stored.fingerprint != 0) {
        bucket.index_by_fingerprint[stored.fingerprint] =
            bucket.tasks.size() - 1;
    }
    if (queue != nullptr && metrics != nullptr && flush_threshold > 0 &&
        bucket.tasks.size() >= flush_threshold) {
        FlushStreetBucket(stored.street, bucket, *queue, *metrics, config);
    }
}

void CollectStreetTasks(const open_spiel::State& state, int player,
                        double reach_prob, int depth,
                        const open_spiel::Policy& policy,
                        const BatchedTraversalConfig& config,
                        std::vector<std::string>& street_order,
                        std::unordered_set<std::string>& seen_streets,
                        StreetBuckets& buckets,
                        BucketDeduper* bucket_deduper, TaskQueue* queue,
                        SchedulerMetrics* metrics,
                        std::size_t flush_threshold) {
    if (state.IsTerminal()) {
        return;
    }

    if (depth >= config.max_subtree_depth) {
        std::string street = DetermineStreet(state, player);
        if (bucket_deduper != nullptr &&
            bucket_deduper->ShouldSkip(state, player, street)) {
            return;
        }
        TraversalTask task{player, state.Clone(), reach_prob, depth, street};
        if (task.state) {
            task.fingerprint = ComputeFingerprint(*task.state, task.player);
        }
        AddTaskToBucket(std::move(task), street_order, seen_streets, buckets,
                        queue, metrics, config, flush_threshold);
        return;
    }

    if (state.IsChanceNode()) {
        for (const auto& outcome : state.ChanceOutcomes()) {
            const open_spiel::Action action = outcome.first;
            const double chance_prob = outcome.second;
            if (chance_prob <= 0.0) {
                continue;
            }
            std::unique_ptr<open_spiel::State> child = state.Clone();
            child->ApplyAction(action);
            CollectStreetTasks(*child, player, reach_prob * chance_prob,
                               depth + 1, policy, config, street_order,
                               seen_streets, buckets, bucket_deduper, queue,
                               metrics, flush_threshold);
        }
        return;
    }

    const int current_player = state.CurrentPlayer();
    if (current_player == player) {
        std::string street = DetermineStreet(state, player);
        if (bucket_deduper != nullptr &&
            bucket_deduper->ShouldSkip(state, player, street)) {
            return;
        }
        TraversalTask task{player, state.Clone(), reach_prob, depth, street};
        if (task.state) {
            task.fingerprint = ComputeFingerprint(*task.state, task.player);
        }
        AddTaskToBucket(std::move(task), street_order, seen_streets, buckets,
                        queue, metrics, config, flush_threshold);
        return;
    }

    const open_spiel::ActionsAndProbs mapping =
        ResolvePolicy(policy, state, current_player);
    for (const auto& [action, prob] : mapping) {
        if (prob <= 0.0) {
            continue;
        }
        std::unique_ptr<open_spiel::State> child = state.Clone();
        child->ApplyAction(action);
        CollectStreetTasks(*child, player, reach_prob * prob, depth + 1, policy,
                           config, street_order, seen_streets, buckets,
                           bucket_deduper, queue, metrics, flush_threshold);
    }
}

std::vector<TraversalBatch> BuildBatchesFromBuckets(
    std::vector<std::string> street_order, StreetBuckets& buckets,
    const BatchedTraversalConfig& config) {
    std::vector<TraversalBatch> batches;
    const std::size_t configured_threads =
        config.num_threads == 0 ? 1 : config.num_threads;
    std::size_t batch_target = std::max<std::size_t>(1, config.target_batch_size);
    if (configured_threads > 1) {
        batch_target = std::max<std::size_t>(batch_target, configured_threads);
    }
    for (const auto& street : street_order) {
        auto bucket_iter = buckets.find(street);
        if (bucket_iter == buckets.end()) {
            continue;
        }
        std::vector<TraversalTask>& tasks = bucket_iter->second.tasks;
        if (tasks.empty()) {
            continue;
        }
        std::size_t idx = 0;
        const std::size_t total = tasks.size();
        std::size_t effective_target = batch_target;
        if (configured_threads > 1 && total > 0) {
            const std::size_t desired_batches =
                std::max<std::size_t>(configured_threads * 4, configured_threads + 4);
            const std::size_t estimated_batches = (effective_target == 0)
                                                     ? total
                                                     : (total + effective_target - 1) /
                                                           effective_target;
            if (estimated_batches < desired_batches) {
                const std::size_t alt_target = std::max<std::size_t>(
                    1, (total + desired_batches - 1) / desired_batches);
                if (alt_target < effective_target || effective_target == 0) {
                    effective_target = alt_target;
                }
            }
            effective_target = std::max<std::size_t>(1, std::min(effective_target, total));
        } else {
            effective_target = std::max<std::size_t>(1, std::min(effective_target, total));
        }
        while (idx < total) {
            const std::size_t block = std::min(effective_target, total - idx);
            TraversalBatch batch;
            batch.street = street;
            batch.tasks.reserve(block);
            for (std::size_t j = 0; j < block; ++j, ++idx) {
                batch.tasks.push_back(std::move(tasks[idx]));
            }
            batch.approx_bytes = batch.tasks.size() * sizeof(TraversalTask);
            batches.push_back(std::move(batch));
        }
    }
    return batches;
}

void DispatchBatches(std::vector<TraversalBatch>& batches, TaskQueue& queue,
                     SchedulerMetrics& metrics,
                     const BatchedTraversalConfig& config) {
    if (batches.empty()) {
        return;
    }
    const std::size_t capacity = std::max<std::size_t>(1, queue.Capacity());
    const std::size_t prefill = std::min(batches.size(), capacity);
    const std::size_t worker_threads = std::max<std::size_t>(
        1, config.num_threads == 0 ? 1 : config.num_threads);
    const std::size_t dynamic_min_depth = std::min<std::size_t>(
        capacity,
        std::max<std::size_t>(worker_threads * 2,
                              capacity / 4 == 0 ? 1 : capacity / 4));
    std::size_t min_depth = config.min_queue_depth > 0
                               ? std::min<std::size_t>(
                                     capacity,
                                     std::max<std::size_t>(config.min_queue_depth,
                                                           worker_threads * 2))
                               : std::max<std::size_t>(1, dynamic_min_depth);
    double tick_ms = config.scheduler_tick_ms;
    if (tick_ms <= 0.0) {
        tick_ms = std::max(5.0, config.max_queue_wait_ms);
    } else {
        tick_ms = std::max(5.0, tick_ms);
    }
    CpuThrottler throttler(config.cpu_target_util, tick_ms, worker_threads,
                           &metrics);

    const std::size_t low_water_mark =
        std::min<std::size_t>(capacity, std::max<std::size_t>(min_depth, worker_threads * 2));
    const std::size_t refill_target = std::min<std::size_t>(
        capacity,
        std::max<std::size_t>(low_water_mark + std::max<std::size_t>(worker_threads, 1),
                              worker_threads * 4));

    auto iter = batches.begin();
    const auto end = batches.end();

    auto skip_empty_batches = [&]() {
        while (iter != end && iter->tasks.empty()) {
            ++iter;
        }
    };

    auto push_next_batch = [&](bool apply_throttle) -> bool {
        skip_empty_batches();
        if (iter == end) {
            return false;
        }
        queue.Push(std::move(*iter));
        if (apply_throttle) {
            throttler.MaybeThrottle();
        }
        ++iter;
        return true;
    };

    skip_empty_batches();
    std::size_t prefills_done = 0;
    while (prefills_done < prefill && push_next_batch(false)) {
        ++prefills_done;
    }

    while (iter != end) {
        const std::size_t current_size = queue.Size();
        if (current_size >= capacity) {
            metrics.SnapshotQueueDepth(current_size);
            const bool throttled = throttler.MaybeThrottle();
            if (!throttled && tick_ms > 0.0) {
                std::this_thread::sleep_for(
                    std::chrono::duration<double, std::milli>(tick_ms));
            } else if (!throttled) {
                std::this_thread::yield();
            }
            continue;
        }

        if (current_size <= low_water_mark) {
            while (queue.Size() < refill_target && iter != end) {
                if (!push_next_batch(true)) {
                    break;
                }
            }
            continue;
        }

        if (!push_next_batch(true)) {
            break;
        }
    }
}

double EvaluateState(open_spiel::State& state, int player, double reach_prob,
                     const open_spiel::Policy& policy,
                     ThreadAccumulator& accumulator) {
    if (state.IsTerminal()) {
        const std::vector<double> returns = state.Rewards();
        if (player >= 0 && player < static_cast<int>(returns.size())) {
            return returns[player];
        }
        return 0.0;
    }
    if (state.IsChanceNode()) {
        double total = 0.0;
        for (const auto& outcome : state.ChanceOutcomes()) {
            const open_spiel::Action action = outcome.first;
            const double chance_prob = outcome.second;
            if (chance_prob <= 0.0) {
                continue;
            }
            std::unique_ptr<open_spiel::State> child = state.Clone();
            child->ApplyAction(action);
            total += chance_prob * EvaluateState(*child, player,
                                                reach_prob * chance_prob,
                                                policy, accumulator);
        }
        return total;
    }

    const int current_player = state.CurrentPlayer();
    if (current_player == player) {
        const std::string info_state =
            state.InformationStateString(player);
        const std::vector<open_spiel::Action> legal_actions =
            state.LegalActions(player);
        std::vector<std::pair<open_spiel::Action, double>> action_values;
        action_values.reserve(legal_actions.size());
        for (const open_spiel::Action action : legal_actions) {
            std::unique_ptr<open_spiel::State> child = state.Clone();
            child->ApplyAction(action);
            const double value = EvaluateState(
                *child, player, reach_prob, policy, accumulator);
            action_values.emplace_back(action, value);
        }
        double best_value = -std::numeric_limits<double>::infinity();
        open_spiel::Action best_action = open_spiel::kInvalidAction;
        auto& stats_map = accumulator.action_stats[info_state];
        for (const auto& [action, value] : action_values) {
            if (reach_prob > 0.0) {
                ActionStat& stat = stats_map[action];
                stat.value_sum += reach_prob * value;
                stat.weight_sum += reach_prob;
            }
            const bool better = value > best_value + kBestResponseTieTol;
            const bool tie = std::fabs(value - best_value) <= kBestResponseTieTol;
            if (better ||
                (tie && (best_action == open_spiel::kInvalidAction ||
                         action < best_action)) ||
                best_action == open_spiel::kInvalidAction) {
                best_value = value;
                best_action = action;
            }
        }
        if (best_action == open_spiel::kInvalidAction && !action_values.empty()) {
            best_action = action_values.front().first;
            best_value = action_values.front().second;
        }
        accumulator.counterfactual_reach[info_state] += reach_prob;
        UpdateBestActionFromStats(info_state, stats_map, accumulator);
        accumulator.cached_policies[info_state] =
            ResolvePolicy(policy, state, player);
        return best_value;
    }

    const open_spiel::ActionsAndProbs mapping =
        ResolvePolicy(policy, state, current_player);
    double total = 0.0;
    for (const auto& [action, prob] : mapping) {
        if (prob <= 0.0) {
            continue;
        }
        std::unique_ptr<open_spiel::State> child = state.Clone();
        child->ApplyAction(action);
        total += prob * EvaluateState(*child, player,
                                      reach_prob * prob, policy, accumulator);
    }
    return total;
}

void SeedBatchesForPlayer(const open_spiel::Game& game,
                          const open_spiel::Policy& policy, int player,
                          const BatchedTraversalConfig& config,
                          TaskQueue& queue, SchedulerMetrics& metrics,
                          BucketDeduper* bucket_deduper) {
    std::unique_ptr<open_spiel::State> root = game.NewInitialState();
    StreetBuckets buckets;
    std::vector<std::string> street_order;
    std::unordered_set<std::string> seen_streets;

    const std::size_t flush_threshold = std::max<std::size_t>(
        std::size_t{1},
        std::max<std::size_t>(config.chunk_limit, config.target_batch_size));

    CollectStreetTasks(*root, player, 1.0, 0, policy, config, street_order,
                       seen_streets, buckets, bucket_deduper, &queue, &metrics,
                       flush_threshold);
    std::vector<TraversalBatch> batches =
        BuildBatchesFromBuckets(std::move(street_order), buckets, config);
    DispatchBatches(batches, queue, metrics, config);
}

void MergeAccumulator(ThreadAccumulator& dst, const ThreadAccumulator& src) {
    dst.best_response_value += src.best_response_value;
    for (const auto& [info, reach] : src.counterfactual_reach) {
        dst.counterfactual_reach[info] += reach;
    }
    for (const auto& [info, policy] : src.cached_policies) {
        dst.cached_policies[info] = policy;
    }
    for (const auto& [info, action_map] : src.action_stats) {
        auto& dst_map = dst.action_stats[info];
        for (const auto& [action, stat] : action_map) {
            ActionStat& aggregate = dst_map[action];
            aggregate.value_sum += stat.value_sum;
            aggregate.weight_sum += stat.weight_sum;
        }
        UpdateBestActionFromStats(info, dst_map, dst);
    }
    dst.seed_checksum ^= src.seed_checksum;
}

}  // namespace

BatchedTraversalResult ComputeBatchedBestResponse(const open_spiel::Game& game,
                                                  const open_spiel::Policy& policy,
                                                  const BatchedTraversalConfig& config,
                                                  BucketDeduper* bucket_deduper) {
    const int num_players = game.NumPlayers();
    BatchedTraversalResult result;
    result.player_deltas.reserve(static_cast<std::size_t>(num_players));

    std::unique_ptr<open_spiel::State> root = game.NewInitialState();
    const auto traversal_start = std::chrono::steady_clock::now();

    std::vector<const open_spiel::Policy*> policies(num_players, &policy);
    const std::vector<double> on_policy_returns =
        open_spiel::algorithms::ExpectedReturns(
            *root, policies, -1, /*use_infostate_get_policy=*/false);

    const std::size_t configured_threads =
        std::max<std::size_t>(config.num_threads == 0 ? 1 : config.num_threads,
                              static_cast<std::size_t>(1));
    const int worker_count =
        std::max<int>(1, static_cast<int>(configured_threads));

    SchedulerMetrics scheduler_metrics;
    const std::size_t queue_capacity =
        config.max_queue_depth > 0
            ? config.max_queue_depth
            : std::max<std::size_t>(configured_threads * 4,
                                    static_cast<std::size_t>(8));
    TaskQueue task_queue(queue_capacity, &scheduler_metrics);

    std::vector<ThreadAccumulator> shared_accumulators(
        static_cast<std::size_t>(num_players));
    std::mutex shared_mutex;

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(worker_count));
    for (int idx = 0; idx < worker_count; ++idx) {
        workers.emplace_back([&, idx]() {
            (void)idx;
            std::vector<ThreadAccumulator> local_accumulators(
                static_cast<std::size_t>(num_players));
            std::vector<bool> dirty(static_cast<std::size_t>(num_players), false);
            const std::size_t reduction_threshold =
                config.reduction_threshold == 0
                    ? std::numeric_limits<std::size_t>::max()
                    : config.reduction_threshold;
            std::size_t processed_since_flush = 0;
            const double initial_cpu_sample = SampleThreadCpuMs();
            bool cpu_sampling_supported = initial_cpu_sample >= 0.0;
            double last_thread_cpu_ms =
                cpu_sampling_supported ? initial_cpu_sample : 0.0;
            auto last_thread_wall = std::chrono::steady_clock::now();
            double pop_wait_ms = config.max_queue_wait_ms;
            if (pop_wait_ms <= 0.0) {
                pop_wait_ms = 0.0;
            } else {
                pop_wait_ms = std::min(pop_wait_ms, 0.01);
            }
            auto record_worker_sample = [&]() {
                const auto now_wall = std::chrono::steady_clock::now();
                if (!cpu_sampling_supported) {
                    last_thread_wall = now_wall;
                    return;
                }
                const double current_cpu_ms = SampleThreadCpuMs();
                if (current_cpu_ms < 0.0) {
                    cpu_sampling_supported = false;
                    last_thread_wall = now_wall;
                    return;
                }
                const double wall_ms = std::chrono::duration_cast<
                    std::chrono::duration<double, std::milli>>(now_wall -
                                                               last_thread_wall)
                                              .count();
                const double cpu_delta = current_cpu_ms - last_thread_cpu_ms;
                last_thread_wall = now_wall;
                last_thread_cpu_ms = current_cpu_ms;
                if (wall_ms <= 0.0 || cpu_delta < 0.0) {
                    return;
                }
                double util = cpu_delta / wall_ms;
                if (util < 0.0) {
                    util = 0.0;
                } else if (util > 1.0) {
                    util = 1.0;
                }
                scheduler_metrics.RecordWorkerSample(util);
            };
            auto flush_locals = [&]() {
                bool any_dirty = false;
                for (bool flag : dirty) {
                    if (flag) {
                        any_dirty = true;
                        break;
                    }
                }
                if (!any_dirty) {
                    processed_since_flush = 0;
                    return;
                }
                const auto flush_start = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lock(shared_mutex);
                    for (int player = 0; player < num_players; ++player) {
                        if (!dirty[static_cast<std::size_t>(player)]) {
                            continue;
                        }
                        dirty[static_cast<std::size_t>(player)] = false;
                        MergeAccumulator(
                            shared_accumulators[static_cast<std::size_t>(player)],
                            local_accumulators[static_cast<std::size_t>(player)]);
                        local_accumulators[static_cast<std::size_t>(player)] =
                            ThreadAccumulator();
                    }
                }
                const double flush_ms = std::chrono::duration_cast<
                    std::chrono::duration<double, std::milli>>(
                        std::chrono::steady_clock::now() - flush_start)
                                            .count();
                scheduler_metrics.RecordFlush(flush_ms);
                processed_since_flush = 0;
            };
            TraversalBatch batch;
            while (true) {
                const auto status =
                    task_queue.Pop(&batch, pop_wait_ms);
                if (status == TaskQueue::PopStatus::kTimeout) {
                    double idle_ms = pop_wait_ms;
                    if (idle_ms <= 0.0) {
                        idle_ms = config.scheduler_tick_ms;
                    }
                    if (idle_ms <= 0.0) {
                        idle_ms = 5.0;
                    }
                    scheduler_metrics.RecordWorkerTimeout(idle_ms);
                    record_worker_sample();
                    continue;
                }
                if (status == TaskQueue::PopStatus::kShutdown) {
                    break;
                }
                if (batch.tasks.empty()) {
                    continue;
                }
                const std::string street_label =
                    batch.street.empty() ? std::string("unknown") : batch.street;
                const std::size_t task_count = batch.tasks.size();
                const auto batch_start = std::chrono::steady_clock::now();
                scheduler_metrics.RecordBatchDequeued(
                    street_label, task_count, batch.approx_bytes);
                for (TraversalTask& task : batch.tasks) {
                    if (!task.state) {
                        continue;
                    }
                    const int player = task.player;
                    if (player < 0 || player >= num_players) {
                        continue;
                    }
                    ThreadAccumulator& accumulator =
                        local_accumulators[static_cast<std::size_t>(player)];
                    const std::uint64_t worker_seed = CombineSeed(
                        config.seed_base,
                        config.seed_stride,
                        static_cast<std::uint64_t>(player),
                        task.fingerprint,
                        static_cast<std::uint64_t>(task.depth));
                    accumulator.seed_checksum ^= worker_seed;
                    const double value = EvaluateState(
                        *task.state, player, task.reach_prob, policy, accumulator);
                    accumulator.best_response_value += task.reach_prob * value;
                    dirty[static_cast<std::size_t>(player)] = true;
                    if (++processed_since_flush >= reduction_threshold) {
                        flush_locals();
                    }
                }
                batch.tasks.clear();
                const double processing_ms = std::chrono::duration_cast<
                    std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - batch_start)
                                                  .count();
                scheduler_metrics.RecordWorkerProcessing(task_count, processing_ms);
                record_worker_sample();
            }
            flush_locals();
            record_worker_sample();
            {
                std::lock_guard<std::mutex> lock(shared_mutex);
                for (int player = 0; player < num_players; ++player) {
                    MergeAccumulator(
                        shared_accumulators[static_cast<std::size_t>(player)],
                        local_accumulators[static_cast<std::size_t>(player)]);
                }
            }
        });
    }

    for (int player = 0; player < num_players; ++player) {
        SeedBatchesForPlayer(game, policy, player, config, task_queue,
                             scheduler_metrics, bucket_deduper);
    }
    task_queue.Shutdown();

    for (auto& thread : workers) {
        thread.join();
    }

    result.player_deltas.clear();
    result.exploitability = 0.0;
    std::unordered_map<int, std::uint64_t> player_seed_checksums;
    player_seed_checksums.reserve(static_cast<std::size_t>(num_players));
    std::uint64_t aggregate_seed_checksum = 0;
    for (int player = 0; player < num_players; ++player) {
        PlayerDelta payload;
        payload.player = player;
        payload.on_policy_value =
            player < static_cast<int>(on_policy_returns.size())
                ? on_policy_returns[player]
                : 0.0;
        payload.best_response_value =
            shared_accumulators[static_cast<std::size_t>(player)].best_response_value;
        payload.delta = payload.best_response_value - payload.on_policy_value;
        result.player_deltas.push_back(payload);
        result.exploitability += payload.delta;

        result.best_response_actions[player] =
            std::move(shared_accumulators[static_cast<std::size_t>(player)]
                          .best_response_actions);
        result.counterfactual_reach[player] =
            std::move(shared_accumulators[static_cast<std::size_t>(player)]
                          .counterfactual_reach);
        result.best_response_action_values[player] =
            std::move(shared_accumulators[static_cast<std::size_t>(player)]
                          .best_response_action_values);
        result.cached_policies[player] =
            std::move(shared_accumulators[static_cast<std::size_t>(player)]
                          .cached_policies);
        const std::uint64_t checksum =
            shared_accumulators[static_cast<std::size_t>(player)].seed_checksum;
        player_seed_checksums[player] = checksum;
        aggregate_seed_checksum ^= checksum;
    }

    const auto traversal_end = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration_cast<
        std::chrono::duration<double>>(traversal_end - traversal_start)
                               .count();

    result.telemetry = scheduler_metrics.BuildTelemetry();
    result.telemetry.seed_base = config.seed_base;
    result.telemetry.seed_stride = config.seed_stride == 0 ? 1 : config.seed_stride;
    result.telemetry.seed_checksum = aggregate_seed_checksum;
    result.telemetry.player_seed_checksums = std::move(player_seed_checksums);
    result.telemetry.wall_time_sec = wall_sec;
    if (wall_sec > 0.0 && result.telemetry.infosets_processed > 0) {
        result.telemetry.infosets_per_sec =
            static_cast<double>(result.telemetry.infosets_processed) / wall_sec;
    } else {
        result.telemetry.infosets_per_sec = 0.0;
    }
    result.telemetry.peak_rss_mb = SamplePeakRssMb();

    return result;
}

}  // namespace poker::mccfr
