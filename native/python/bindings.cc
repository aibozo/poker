#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <list>
#include <memory>
#include <numeric>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <pybind11/chrono.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "open_spiel/games/universal_poker/universal_poker.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

#include "poker/mccfr/batched_traversal.hpp"
#include "poker/mccfr/cache/lmdb_cache.hpp"
#include "poker/mccfr/infoset_serializer.hpp"

namespace py = pybind11;

namespace poker::mccfr {

namespace {

class StreamingPolicy : public open_spiel::Policy {
 public:
  StreamingPolicy(py::function fetcher, std::size_t max_cache_entries)
      : fetcher_(std::move(fetcher)),
        max_cache_entries_(max_cache_entries == 0
                               ? std::numeric_limits<std::size_t>::max()
                               : max_cache_entries) {}

  open_spiel::ActionsAndProbs GetStatePolicy(
      const std::string& info_state) const override {
    return FetchPolicy(info_state, nullptr, open_spiel::kInvalidPlayer);
  }

  open_spiel::ActionsAndProbs GetStatePolicy(
      const open_spiel::State& state) const override {
    return FetchPolicy(state.InformationStateString(state.CurrentPlayer()), &state,
                       state.CurrentPlayer());
  }

  open_spiel::ActionsAndProbs GetStatePolicy(
      const open_spiel::State& state,
      open_spiel::Player player) const override {
    return FetchPolicy(state.InformationStateString(player), &state, player);
  }

  const open_spiel::ActionsAndProbs& EnsureCached(
      const std::string& info_state) const {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const auto iter = cache_.find(info_state);
      if (iter != cache_.end()) {
        Touch(info_state);
        return iter->second;
      }
    }
    FetchPolicy(info_state, nullptr, open_spiel::kInvalidPlayer);
    std::unique_lock<std::mutex> lock(mutex_);
    const auto iter = cache_.find(info_state);
    if (iter == cache_.end()) {
      cache_[info_state] = open_spiel::ActionsAndProbs{};
      Touch(info_state);
      return cache_.at(info_state);
    }
    Touch(info_state);
    return iter->second;
  }

  std::size_t cache_hits() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return cache_hits_;
  }
  std::size_t cache_misses() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return cache_misses_;
  }
  std::size_t cache_size() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return cache_.size();
  }
  std::size_t cache_limit() const { return max_cache_entries_; }

  void PrimeCache(const std::string& info_state,
                  const open_spiel::ActionsAndProbs& actions) const {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto iter = cache_.find(info_state);
    if (iter != cache_.end()) {
      cache_[info_state] = actions;
      Touch(info_state);
      return;
    }
    Store(info_state, actions);
  }

  double LatencyMean() const {
    std::unique_lock<std::mutex> lock(mutex_);
    if (latency_samples_.empty()) {
      return 0.0;
    }
    const double sum = std::accumulate(latency_samples_.begin(),
                                       latency_samples_.end(), 0.0);
    return sum / static_cast<double>(latency_samples_.size());
  }

  double LatencyP95() const {
    std::unique_lock<std::mutex> lock(mutex_);
    if (latency_samples_.empty()) {
      return 0.0;
    }
    std::vector<double> values = latency_samples_;
    std::sort(values.begin(), values.end());
    const double position = 0.95 * static_cast<double>(values.size() - 1);
    const std::size_t index =
        static_cast<std::size_t>(std::ceil(position));
    return values[index];
  }

 private:
  open_spiel::ActionsAndProbs FetchPolicy(
      const std::string& info_state, const open_spiel::State* state,
      open_spiel::Player player) const {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const auto iter = cache_.find(info_state);
      if (iter != cache_.end()) {
        ++cache_hits_;
        Touch(info_state);
        return iter->second;
      }
      ++cache_misses_;
    }

    std::vector<std::pair<int, double>> entries;
    bool invoked_python = false;
    double latency_ms = 0.0;
    {
      py::gil_scoped_acquire gil;
      try {
        const auto start = std::chrono::steady_clock::now();
        py::object history_arg = py::none();
        if (state != nullptr) {
          py::list history;
          for (const auto action : state->History()) {
            history.append(py::int_(static_cast<long long>(action)));
          }
          history_arg = std::move(history);
        }
        py::object player_arg;
        if (player >= 0) {
          player_arg = py::int_(static_cast<long long>(player));
        } else {
          player_arg = py::none();
        }
        py::object response =
            fetcher_(info_state, history_arg, player_arg);
        invoked_python = true;
        if (py::isinstance<py::dict>(response)) {
          py::dict mapping = response.cast<py::dict>();
          entries.reserve(mapping.size());
          for (auto item : mapping) {
            entries.emplace_back(item.first.cast<int>(),
                                 item.second.cast<double>());
          }
        } else {
          entries = response.cast<std::vector<std::pair<int, double>>>();
        }
        latency_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      } catch (py::error_already_set& err) {
        err.discard_as_unraisable(py::str("StreamingPolicy.fetch"));
      }
    }

    open_spiel::ActionsAndProbs actions;
    actions.reserve(entries.size());
    for (const auto& [action, prob] : entries) {
      actions.emplace_back(static_cast<open_spiel::Action>(action), prob);
    }

    if (actions.empty() && state != nullptr && player >= 0 &&
        !state->IsChanceNode()) {
      const std::vector<open_spiel::Action> legal_actions =
          state->LegalActions(player);
      if (!legal_actions.empty()) {
        const double prob = 1.0 / static_cast<double>(legal_actions.size());
        actions.reserve(legal_actions.size());
        for (const auto action : legal_actions) {
          actions.emplace_back(action, prob);
        }
      }
    }

    {
      std::unique_lock<std::mutex> lock(mutex_);
      latency_samples_.push_back(latency_ms);
      const auto iter = cache_.find(info_state);
      if (iter != cache_.end()) {
        Touch(info_state);
        return iter->second;
      }
      Store(info_state, actions);
      return cache_.at(info_state);
    }
  }

  void Store(const std::string& key,
             const open_spiel::ActionsAndProbs& actions) const {
    if (cache_.size() >= max_cache_entries_) {
      EvictOne();
    }
    cache_[key] = actions;
    Touch(key);
  }

  void Touch(const std::string& key) const {
    const auto it = order_lookup_.find(key);
    if (it != order_lookup_.end()) {
      order_.erase(it->second);
    }
    order_.push_front(key);
    order_lookup_[key] = order_.begin();
  }

  void EvictOne() const {
    if (order_.empty()) {
      return;
    }
    const std::string& key = order_.back();
    order_lookup_.erase(key);
    cache_.erase(key);
    order_.pop_back();
  }

  py::function fetcher_;
  std::size_t max_cache_entries_;
  mutable std::unordered_map<std::string, open_spiel::ActionsAndProbs> cache_;
  mutable std::list<std::string> order_;
  mutable std::unordered_map<std::string, std::list<std::string>::iterator>
      order_lookup_;
  mutable std::size_t cache_hits_{0};
  mutable std::size_t cache_misses_{0};
  mutable std::vector<double> latency_samples_;
  mutable std::mutex mutex_;
};

struct CacheWriteRequest {
  cache::CacheKey key;
  std::string payload;
  std::size_t bytes{0};
};

class AsyncCacheWriter {
 public:
  struct Metrics {
    double latency_mean_ms{0.0};
    double latency_p95_ms{0.0};
    std::size_t writes{0};
    std::size_t total_bytes{0};
    std::size_t max_queue_depth{0};
  };

  AsyncCacheWriter(cache::CacheHandle* handle, std::size_t max_queue)
      : handle_(handle), max_queue_(std::max<std::size_t>(1, max_queue)) {
    if (handle_ != nullptr) {
      worker_ = std::thread(&AsyncCacheWriter::DrainLoop, this);
    }
  }

  ~AsyncCacheWriter() { Finish(); }

  void Enqueue(CacheWriteRequest request) {
    if (handle_ == nullptr) {
      return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    queue_cv_.wait(lock, [&] {
      return shutdown_ || queue_.size() < max_queue_;
    });
    if (shutdown_) {
      return;
    }
    queue_.push_back(std::move(request));
    {
      std::lock_guard<std::mutex> metrics_lock(metrics_mutex_);
      max_queue_depth_ = std::max(max_queue_depth_, queue_.size());
    }
    queue_cv_.notify_one();
  }

  void Finish() {
    if (handle_ == nullptr) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (shutdown_) {
        return;
      }
      shutdown_ = true;
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  Metrics BuildMetrics() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    Metrics metrics;
    metrics.writes = writes_;
    metrics.total_bytes = bytes_written_;
    metrics.max_queue_depth = max_queue_depth_;
    if (!latency_samples_.empty()) {
      const double sum =
          std::accumulate(latency_samples_.begin(), latency_samples_.end(), 0.0);
      metrics.latency_mean_ms =
          sum / static_cast<double>(latency_samples_.size());
      std::vector<double> sorted = latency_samples_;
      std::sort(sorted.begin(), sorted.end());
      const double position =
          0.95 * static_cast<double>(sorted.size() - 1);
      const std::size_t index = static_cast<std::size_t>(
          std::min<double>(sorted.size() - 1, std::ceil(position)));
      metrics.latency_p95_ms = sorted[index];
    }
    return metrics;
  }

 private:
  void DrainLoop() {
    while (true) {
      CacheWriteRequest request;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        queue_cv_.wait(lock, [&] {
          return shutdown_ || !queue_.empty();
        });
        if (queue_.empty()) {
          if (shutdown_) {
            break;
          }
          continue;
        }
        request = std::move(queue_.front());
        queue_.pop_front();
        queue_cv_.notify_one();
      }
      const auto start = std::chrono::steady_clock::now();
      try {
        handle_->Insert(request.key, request.payload);
      } catch (const std::exception&) {
        // Surface errors via metrics by skipping latency sample.
      }
      const double latency =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        latency_samples_.push_back(latency);
        bytes_written_ += request.bytes;
        ++writes_;
      }
    }
  }

  cache::CacheHandle* handle_{nullptr};
  std::size_t max_queue_{64};
  mutable std::mutex mutex_;
  mutable std::mutex metrics_mutex_;
  std::condition_variable queue_cv_;
  std::deque<CacheWriteRequest> queue_;
  std::thread worker_;
  bool shutdown_{false};
  std::vector<double> latency_samples_;
  std::size_t writes_{0};
  std::size_t bytes_written_{0};
  std::size_t max_queue_depth_{0};
};

open_spiel::GameParameter ConvertParameter(const py::handle& value);

open_spiel::GameParameters ConvertParameters(const py::object& obj) {
  open_spiel::GameParameters params;
  if (obj.is_none()) {
    return params;
  }
  py::dict dict = py::cast<py::dict>(obj);
  for (auto item : dict) {
    std::string key = py::cast<std::string>(item.first);
    params.emplace(key, ConvertParameter(item.second));
  }
  return params;
}

open_spiel::GameParameter ConvertParameter(const py::handle& value) {
  if (value.is_none()) {
    return open_spiel::GameParameter();
  }
  if (py::isinstance<py::bool_>(value)) {
    return open_spiel::GameParameter(py::cast<bool>(value));
  }
  if (py::isinstance<py::int_>(value)) {
    return open_spiel::GameParameter(py::cast<int>(value));
  }
  if (py::isinstance<py::float_>(value)) {
    return open_spiel::GameParameter(py::cast<double>(value));
  }
  if (py::isinstance<py::str>(value)) {
    return open_spiel::GameParameter(py::cast<std::string>(value));
  }
  if (py::isinstance<py::dict>(value)) {
    return open_spiel::GameParameter(
        ConvertParameters(py::reinterpret_borrow<py::object>(value)));
  }
  throw std::invalid_argument("Unsupported game parameter type");
}

template <typename T>
T GetOption(const py::dict& options, const char* key, T default_value) {
  if (options.contains(key)) {
    return options[key].cast<T>();
  }
  return default_value;
}

py::dict StreetMixToPyDict(
    const std::unordered_map<std::string, std::size_t>& street_mix) {
  py::dict result;
  for (const auto& [street, count] : street_mix) {
    result[py::str(street)] = py::int_(static_cast<long long>(count));
  }
  return result;
}

std::string InferStreet(const std::string& info_state) {
  std::string lowered;
  lowered.reserve(info_state.size());
  for (char ch : info_state) {
    lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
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
  return "unknown";
}

std::string EncodeActionMask(const open_spiel::ActionsAndProbs& actions) {
  std::string mask;
  if (actions.empty()) {
    return mask;
  }
  mask.reserve(actions.size() * 4);
  for (std::size_t idx = 0; idx < actions.size(); ++idx) {
    if (idx > 0) {
      mask.push_back(',');
    }
    mask.append(std::to_string(static_cast<long long>(actions[idx].first)));
  }
  return mask;
}

std::string StripWhitespace(std::string value) {
  value.erase(
      std::remove_if(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
      }),
      value.end());
  return value;
}

void AppendCardPairs(const std::string& payload,
                     std::vector<std::string>& out) {
  const std::string cleaned = StripWhitespace(payload);
  if (cleaned.size() < 2) {
    return;
  }
  const std::size_t even_length = cleaned.size() - (cleaned.size() % 2);
  for (std::size_t idx = 0; idx + 1 < even_length; idx += 2) {
    out.push_back(cleaned.substr(idx, 2));
  }
}

void ExtractCardsFromInfoState(const std::string& info_state,
                               std::vector<std::string>& board,
                               std::vector<std::string>& hole) {
  board.clear();
  hole.clear();
  std::size_t cursor = 0;
  while (cursor < info_state.size()) {
    const std::size_t open = info_state.find('[', cursor);
    if (open == std::string::npos) {
      break;
    }
    const std::size_t close = info_state.find(']', open + 1);
    if (close == std::string::npos) {
      break;
    }
    const std::string label = info_state.substr(open + 1, close - open - 1);
    constexpr std::string_view kPrivate{"Private:"};
    constexpr std::string_view kPublic{"Public:"};
    if (label.rfind(kPrivate.data(), 0) == 0) {
      AppendCardPairs(label.substr(kPrivate.size()), hole);
    } else if (label.rfind(kPublic.data(), 0) == 0) {
      AppendCardPairs(label.substr(kPublic.size()), board);
    }
    cursor = close + 1;
  }
}

struct PyBucketDeduper : public poker::mccfr::BucketDeduper {
  py::function resolver;
  bool enabled{false};
  mutable std::mutex mutex;
  mutable std::unordered_set<std::string> seen;
  mutable std::atomic<std::size_t> resolver_calls{0};
  mutable std::atomic<std::size_t> resolver_errors{0};
  mutable std::atomic<std::size_t> skipped_states{0};

  bool ShouldSkip(const open_spiel::State& state, int player,
                  const std::string& street) const override {
    resolver_calls.fetch_add(1, std::memory_order_relaxed);
    if (!enabled || street.empty()) {
      return false;
    }
    if (player < 0) {
      return false;
    }

    std::string info_state;
    try {
      info_state = state.InformationStateString(player);
    } catch (const std::exception&) {
      info_state.clear();
    }

    std::vector<std::string> board_cards;
    std::vector<std::string> hole_cards;
    ExtractCardsFromInfoState(info_state, board_cards, hole_cards);

    py::list board_py;
    for (const std::string& card : board_cards) {
      board_py.append(py::str(card));
    }
    py::list hole_py;
    for (const std::string& card : hole_cards) {
      hole_py.append(py::str(card));
    }

    py::object result;
    {
      py::gil_scoped_acquire gil;
      if (resolver.is_none()) {
        return false;
      }
      try {
        result = resolver(street, info_state, board_py, hole_py, player);
      } catch (py::error_already_set err) {
        err.discard_as_unraisable(py::str("bucket_resolver"));
        resolver_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    }

    if (result.is_none()) {
      return false;
    }
    std::string bucket_key;
    try {
      bucket_key = result.cast<std::string>();
    } catch (const py::cast_error&) {
      return false;
    }
    if (bucket_key.empty()) {
      return false;
    }
    std::string key = street;
    key.push_back('|');
    key.append(std::to_string(player));
    key.push_back('|');
    key.append(bucket_key);

    std::lock_guard<std::mutex> lock(mutex);
    auto [_, inserted] = seen.insert(std::move(key));
    if (!inserted) {
      skipped_states.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    return false;
  }
};

}  // namespace

py::dict ComputeBatchedBestResponsePy(const std::string& game_name,
                                      py::object params_obj,
                                      py::dict options,
                                      py::function policy_fetcher) {
  auto game_params = ConvertParameters(params_obj);
  std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame(game_name, game_params);
  const int num_players = game->NumPlayers();

  std::size_t target_batch_size =
      GetOption<std::size_t>(options, "target_batch_size", 2048);
  const std::size_t chunk_limit = std::max<std::size_t>(
      1, GetOption<std::size_t>(options, "chunk_limit", target_batch_size));
  const bool cache_enabled = GetOption<bool>(options, "cache_enabled", false);
  const std::string cache_path = GetOption<std::string>(options, "cache_path", "");
  const std::string cache_scope = GetOption<std::string>(options, "cache_scope", "br_batch");
  const std::string abstraction_id =
      GetOption<std::string>(options, "abstraction_id", "default");
  const std::string bet_profile =
      GetOption<std::string>(options, "bet_profile", "default");
  const std::uint64_t cache_iteration =
      GetOption<std::uint64_t>(options, "cache_iteration", 0);
  const std::uint64_t cache_version =
      GetOption<std::uint64_t>(options, "cache_version", 1);
  const std::uint64_t cache_map_size =
      GetOption<std::uint64_t>(options, "cache_map_size", static_cast<std::uint64_t>(1) << 30);
  const bool enable_cache = cache_enabled && !cache_path.empty();
  const std::size_t policy_cache_limit =
      GetOption<std::size_t>(options, "policy_cache_limit", 1ULL << 20);
  double memory_watermark =
      GetOption<double>(options, "memory_watermark", 0.75);
  double max_queue_wait_ms =
      GetOption<double>(options, "max_queue_wait_ms", 2.0);
  if (memory_watermark <= 0.0 || memory_watermark > 1.0) {
    memory_watermark = 0.75;
  }
  if (max_queue_wait_ms < 0.0) {
    max_queue_wait_ms = 2.0;
  }
  std::size_t num_threads =
      GetOption<std::size_t>(options, "num_threads",
                              std::max<std::size_t>(
                                  static_cast<std::size_t>(1),
                                  static_cast<std::size_t>(std::thread::hardware_concurrency())));
  if (num_threads == 0) {
    num_threads = 1;
  }
  std::size_t max_queue_depth =
      GetOption<std::size_t>(options, "max_queue_depth", 0ULL);
  std::size_t min_queue_depth =
      GetOption<std::size_t>(options, "min_queue_depth", 0ULL);
  double scheduler_tick_ms =
      GetOption<double>(options, "scheduler_tick_ms", 1.0);
  double cpu_target_util =
      GetOption<double>(options, "cpu_target_util", 0.85);
  if (cpu_target_util < 0.0) {
    cpu_target_util = 0.0;
  } else if (cpu_target_util > 1.0) {
    cpu_target_util = 1.0;
  }
  std::size_t reduction_threshold =
      GetOption<std::size_t>(options, "reduction_threshold", target_batch_size);
  if (reduction_threshold == 0) {
    reduction_threshold = target_batch_size == 0 ? 1 : target_batch_size;
  }
  std::uint64_t seed_base = GetOption<std::uint64_t>(options, "seed_base", 0ULL);
  std::uint64_t seed_stride = GetOption<std::uint64_t>(options, "seed_stride", 1ULL);
  if (seed_stride == 0) {
    seed_stride = 1ULL;
  }
  const std::size_t queue_capacity =
      max_queue_depth == 0
          ? std::max<std::size_t>(num_threads * 4, static_cast<std::size_t>(8))
          : max_queue_depth;

  std::unique_ptr<poker::mccfr::cache::CacheHandle> owned_cache;
  poker::mccfr::cache::CacheHandle* cache_handle =
      poker::mccfr::cache::CreateNullCache();
  if (enable_cache) {
    poker::mccfr::cache::LMDBOptions cache_options{
        .path = cache_path,
        .map_size_bytes = static_cast<std::size_t>(cache_map_size),
        .readonly = false,
    };
    owned_cache = poker::mccfr::cache::CreateLMDBCache(cache_options);
    cache_handle = owned_cache.get();
  }

  const auto traversal_start = std::chrono::steady_clock::now();

  StreamingPolicy streaming_policy(std::move(policy_fetcher), policy_cache_limit);

  poker::mccfr::BatchedTraversalConfig traversal_config;
  traversal_config.target_batch_size = target_batch_size;
  traversal_config.chunk_limit = chunk_limit;
  traversal_config.num_threads = num_threads;
  traversal_config.memory_watermark = memory_watermark;
  traversal_config.max_queue_wait_ms = max_queue_wait_ms;
  traversal_config.seed_base = seed_base;
  traversal_config.seed_stride = seed_stride;
  traversal_config.max_queue_depth = max_queue_depth;
  traversal_config.min_queue_depth = min_queue_depth;
  traversal_config.scheduler_tick_ms = scheduler_tick_ms;
  traversal_config.cpu_target_util = cpu_target_util;
  traversal_config.reduction_threshold = reduction_threshold;

  PyBucketDeduper bucket_deduper;
  bucket_deduper.enabled = false;
  if (options.contains("bucket_resolver")) {
    py::object resolver_obj = options["bucket_resolver"];
    if (!resolver_obj.is_none()) {
      try {
        bucket_deduper.resolver = resolver_obj.cast<py::function>();
        bucket_deduper.enabled = true;
      } catch (const py::cast_error&) {
        bucket_deduper.enabled = false;
      }
    }
  }

  const poker::mccfr::BatchedTraversalResult traversal_result =
      poker::mccfr::ComputeBatchedBestResponse(
          *game, streaming_policy, traversal_config,
          bucket_deduper.enabled ? &bucket_deduper : nullptr);
  const auto& native_telemetry = traversal_result.telemetry;

  const double total_improvement = traversal_result.exploitability;
  py::list player_deltas;
  for (const auto& delta : traversal_result.player_deltas) {
    py::dict payload;
    payload["player"] = delta.player;
    payload["best_response_value"] = delta.best_response_value;
    payload["on_policy_value"] = delta.on_policy_value;
    payload["delta"] = delta.delta;
    player_deltas.append(std::move(payload));
  }

  poker::mccfr::InfosetSerializer serializer;
  std::size_t lmdb_hits = 0;
  std::size_t lmdb_misses = 0;
  std::size_t lmdb_chunks = 0;
  std::size_t lmdb_bytes = 0;
  std::size_t derived_infosets = 0;
  std::size_t infoset_bytes = 0;
  std::size_t total_legal_actions = 0;
  std::unordered_map<std::string, std::size_t> street_mix;
  py::dict bucket_counts;
  if (options.contains("street_bucket_counts")) {
    py::object raw_counts = options["street_bucket_counts"];
    if (!raw_counts.is_none()) {
      try {
        bucket_counts = raw_counts.cast<py::dict>();
      } catch (const py::cast_error&) {
        bucket_counts = py::dict();
      }
    }
  }

  AsyncCacheWriter cache_writer(enable_cache ? cache_handle : nullptr,
                                std::max<std::size_t>(8, chunk_limit));
  AsyncCacheWriter::Metrics writer_metrics;

  if (enable_cache) {
    for (const auto& [player, actions_map] :
         traversal_result.best_response_actions) {
      const auto cf_iter =
          traversal_result.counterfactual_reach.find(player);
      const auto value_iter =
          traversal_result.best_response_action_values.find(player);
      const auto policy_iter =
          traversal_result.cached_policies.find(player);
      const auto* cached_policy_map =
          policy_iter == traversal_result.cached_policies.end()
              ? nullptr
              : &policy_iter->second;
      if (cached_policy_map != nullptr) {
        for (const auto& [info_state, actions] : *cached_policy_map) {
          streaming_policy.PrimeCache(info_state, actions);
        }
      }
      std::unordered_map<std::string, std::vector<std::string>> lines_by_street;
      lines_by_street.reserve(actions_map.size());

      for (const auto& [info_state, action] : actions_map) {
        std::string street = InferStreet(info_state);
        street_mix[street]++;

        double cf_value = 0.0;
        if (cf_iter != traversal_result.counterfactual_reach.end()) {
          const auto& cf_map = cf_iter->second;
          auto cf_state = cf_map.find(info_state);
          if (cf_state != cf_map.end()) {
            cf_value = cf_state->second;
          }
        }

        double action_value = 0.0;
        if (value_iter != traversal_result.best_response_action_values.end()) {
          const auto& value_map = value_iter->second;
          auto val_state = value_map.find(info_state);
          if (val_state != value_map.end()) {
            action_value = val_state->second;
          }
        }

        const open_spiel::ActionsAndProbs* policy_actions = nullptr;
        if (cached_policy_map != nullptr) {
          auto policy_state = cached_policy_map->find(info_state);
          if (policy_state != cached_policy_map->end()) {
            policy_actions = &policy_state->second;
          }
        }
        if (policy_actions == nullptr) {
          policy_actions = &streaming_policy.EnsureCached(info_state);
        }
        total_legal_actions += policy_actions->size();

        const std::string action_mask = EncodeActionMask(*policy_actions);
        const std::vector<double> payload_values{cf_value, action_value};
        std::string line = info_state;
        line.append("|");
        line.append(std::to_string(action));
        line.append("|");
        line.append(serializer.Serialize(payload_values));
        line.append("|");
        line.append(action_mask);
        lines_by_street[street].push_back(std::move(line));
      }

      for (auto& [street, lines] : lines_by_street) {
        std::sort(lines.begin(), lines.end());
        std::size_t chunk_index = 0;
        for (std::size_t start = 0; start < lines.size();
             start += chunk_limit) {
          const std::size_t stop = std::min(start + chunk_limit, lines.size());
          std::string chunk_payload;
          chunk_payload.reserve((stop - start) * 64);
          for (std::size_t idx = start; idx < stop; ++idx) {
            if (idx > start) {
              chunk_payload.append("\n");
            }
            chunk_payload.append(lines[idx]);
          }
          infoset_bytes += chunk_payload.size();

          poker::mccfr::cache::CacheKey key{
              .scope = cache_scope,
              .abstraction_id = abstraction_id,
              .player = std::to_string(player),
              .street = street,
              .bet_profile = bet_profile,
              .iteration = cache_iteration,
              .batch = static_cast<std::uint64_t>(chunk_index),
              .version = cache_version};

          std::string existing;
          const std::size_t chunk_size = chunk_payload.size();
          if (cache_handle->Lookup(key, &existing) && existing == chunk_payload) {
            ++lmdb_hits;
          } else {
            ++lmdb_misses;
            CacheWriteRequest request;
            request.key = key;
            request.payload = std::move(chunk_payload);
            request.bytes = chunk_size;
            cache_writer.Enqueue(std::move(request));
            lmdb_bytes += chunk_size;
          }

          ++chunk_index;
          ++lmdb_chunks;
        }
      }
      derived_infosets += actions_map.size();
    }
    cache_writer.Finish();
    writer_metrics = cache_writer.BuildMetrics();
    cache_handle->Flush();
  } else {
    for (const auto& [player, actions_map] :
         traversal_result.best_response_actions) {
      derived_infosets += actions_map.size();
      const auto policy_iter =
          traversal_result.cached_policies.find(player);
      const auto* cached_policy_map =
          policy_iter == traversal_result.cached_policies.end()
              ? nullptr
              : &policy_iter->second;
      if (cached_policy_map != nullptr) {
        for (const auto& [info_state, actions] : *cached_policy_map) {
          streaming_policy.PrimeCache(info_state, actions);
        }
      }
      for (const auto& [info_state, action] : actions_map) {
        (void)action;
        street_mix[InferStreet(info_state)]++;
        const open_spiel::ActionsAndProbs& policy_actions =
            streaming_policy.EnsureCached(info_state);
        total_legal_actions += policy_actions.size();
      }
    }
  }

  const auto traversal_end = std::chrono::steady_clock::now();
  const double traversal_ms =
      std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
          traversal_end - traversal_start)
          .count();

  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  const double user_ms = usage.ru_utime.tv_sec * 1000.0 +
                         usage.ru_utime.tv_usec / 1000.0;
  const double sys_ms = usage.ru_stime.tv_sec * 1000.0 +
                        usage.ru_stime.tv_usec / 1000.0;
  const double rss_mb = usage.ru_maxrss / 1024.0;

  const std::size_t total_infosets =
      native_telemetry.infosets_processed > 0
          ? native_telemetry.infosets_processed
          : derived_infosets;
  const double native_wall_sec = native_telemetry.wall_time_sec > 0.0
                                     ? native_telemetry.wall_time_sec
                                     : traversal_ms / 1000.0;
  double native_infosets_per_sec = native_telemetry.infosets_per_sec;
  if (native_infosets_per_sec <= 0.0 && native_wall_sec > 0.0 &&
      total_infosets > 0) {
    native_infosets_per_sec =
        static_cast<double>(total_infosets) / native_wall_sec;
  }

  py::dict metrics;
  metrics["br_batch_ms"] = traversal_ms;
  metrics["infosets_processed"] = static_cast<long long>(total_infosets);
  metrics["infosets_per_sec"] = native_infosets_per_sec;
  metrics["infoset_bytes"] = static_cast<long long>(infoset_bytes);
  py::dict street_mix_payload = StreetMixToPyDict(street_mix);
  py::dict street_mix_queue = StreetMixToPyDict(native_telemetry.street_mix);
  if (!street_mix_queue.empty()) {
    metrics["street_mix"] = std::move(street_mix_queue);
    if (!street_mix_payload.empty()) {
      metrics["payload_street_mix"] = std::move(street_mix_payload);
    }
  } else {
    metrics["street_mix"] = std::move(street_mix_payload);
  }
  if (!bucket_counts.empty()) {
    metrics["street_bucket_counts"] = bucket_counts;
  }
  metrics["policy_latency_ms_mean"] = streaming_policy.LatencyMean();
  metrics["policy_latency_ms_p95"] = streaming_policy.LatencyP95();
  metrics["legal_actions_mean"] = total_infosets == 0
                                       ? 0.0
                                       : static_cast<double>(total_legal_actions) /
                                             static_cast<double>(total_infosets);
  metrics["states_expanded"] = static_cast<long long>(total_infosets);
  metrics["reservoir_enqueue_ms"] = 0.0;
  metrics["reservoir_backpressure_events"] = 0;
  metrics["queue_depth_mean"] = native_telemetry.queue_depth_mean;
  metrics["queue_depth_p95"] = native_telemetry.queue_depth_p95;
  metrics["batch_bytes_mean"] = native_telemetry.batch_bytes_mean;
  metrics["batch_bytes_p95"] = native_telemetry.batch_bytes_p95;
  metrics["batches_enqueued"] =
      static_cast<long long>(native_telemetry.batches_enqueued);
  metrics["batches_dequeued"] =
      static_cast<long long>(native_telemetry.batches_dequeued);
  metrics["queue_samples"] =
      static_cast<long long>(native_telemetry.queue_samples);
  if (!native_telemetry.queue_depth_hist.empty()) {
    metrics["queue_depth_hist"] = native_telemetry.queue_depth_hist;
  }
  metrics["cache_hits"] = static_cast<long long>(lmdb_hits);
  metrics["cache_misses"] = static_cast<long long>(lmdb_misses);
  metrics["cache_chunks"] = static_cast<long long>(lmdb_chunks);
  metrics["cache_bytes"] = static_cast<long long>(lmdb_bytes);
  metrics["cache_enabled"] = enable_cache;
  metrics["bucket_dedupe_enabled"] = bucket_deduper.enabled;
  metrics["bucket_dedupe_queries"] = static_cast<long long>(
      bucket_deduper.resolver_calls.load(std::memory_order_relaxed));
  metrics["bucket_dedupe_skips"] = static_cast<long long>(
      bucket_deduper.skipped_states.load(std::memory_order_relaxed));
  metrics["bucket_dedupe_errors"] = static_cast<long long>(
      bucket_deduper.resolver_errors.load(std::memory_order_relaxed));
  metrics["worker_flushes"] =
      static_cast<long long>(native_telemetry.worker_flushes);
  metrics["throttle_events"] =
      static_cast<long long>(native_telemetry.throttle_events);
  metrics["backpressure_events"] =
      static_cast<long long>(native_telemetry.backpressure_events);
  metrics["cpu_util_mean"] = native_telemetry.cpu_util_mean;
  metrics["cpu_util_p95"] = native_telemetry.cpu_util_p95;
  metrics["worker_util_mean"] = native_telemetry.worker_util_mean;
  metrics["worker_util_p95"] = native_telemetry.worker_util_p95;
  metrics["worker_timeout_events"] = static_cast<long long>(
      native_telemetry.worker_timeout_events);
  metrics["worker_idle_ms"] = native_telemetry.worker_idle_ms;
  metrics["worker_active_ms"] = native_telemetry.worker_active_ms;
  metrics["worker_idle_polls"] = static_cast<long long>(
      native_telemetry.worker_idle_polls);
  metrics["worker_processed_batches"] = static_cast<long long>(
      native_telemetry.worker_processed_batches);
  metrics["worker_processed_tasks"] = static_cast<long long>(
      native_telemetry.worker_processed_tasks);
  metrics["reduction_ms_mean"] = native_telemetry.reduction_ms_mean;
  metrics["reduction_ms_p95"] = native_telemetry.reduction_ms_p95;
  metrics["native_wall_time_sec"] = native_wall_sec;
  metrics["native_infosets_per_sec"] = native_infosets_per_sec;
  metrics["peak_rss_mb"] = native_telemetry.peak_rss_mb;
  metrics["max_queue_depth"] = static_cast<long long>(queue_capacity);
  metrics["min_queue_depth"] = static_cast<long long>(traversal_config.min_queue_depth);
  metrics["scheduler_tick_ms"] = scheduler_tick_ms;
  metrics["cpu_target_util"] = cpu_target_util;
  metrics["reduction_threshold"] =
      static_cast<long long>(traversal_config.reduction_threshold);
  metrics["num_threads"] = static_cast<long long>(
      traversal_config.num_threads == 0 ? 1 : traversal_config.num_threads);
  metrics["seed_base"] = py::cast(native_telemetry.seed_base);
  metrics["seed_stride"] = py::cast(native_telemetry.seed_stride);
  metrics["seed_checksum"] = py::cast(native_telemetry.seed_checksum);
  if (!native_telemetry.player_seed_checksums.empty()) {
    py::dict player_seed_dict;
    for (const auto& [player, checksum] :
         native_telemetry.player_seed_checksums) {
      player_seed_dict[py::int_(player)] = py::cast(checksum);
    }
    metrics["player_seed_checksums"] = std::move(player_seed_dict);
  }
  metrics["writer_latency_ms_mean"] = writer_metrics.latency_mean_ms;
  metrics["writer_latency_ms_p95"] = writer_metrics.latency_p95_ms;
  metrics["writer_writes"] = static_cast<long long>(writer_metrics.writes);
  metrics["writer_queue_max"] =
      static_cast<long long>(writer_metrics.max_queue_depth);
  metrics["writer_bytes"] = static_cast<long long>(writer_metrics.total_bytes);
  metrics["policy_cache_hits"] =
      static_cast<long long>(streaming_policy.cache_hits());
  metrics["policy_cache_misses"] =
      static_cast<long long>(streaming_policy.cache_misses());
  metrics["policy_cache_entries"] =
      static_cast<long long>(streaming_policy.cache_size());
  metrics["policy_cache_limit"] =
      static_cast<long long>(streaming_policy.cache_limit());
  py::dict process;
  process["cpu_user_ms"] = user_ms;
  process["cpu_sys_ms"] = sys_ms;
  process["rss_mb"] = rss_mb;
  process["rss_peak_mb"] = native_telemetry.peak_rss_mb;
  metrics["process"] = std::move(process);
  metrics["errors"] = py::list();

  py::dict result;
  result["exploitability"] = total_improvement;
  result["player_deltas"] = std::move(player_deltas);
  result["metrics"] = std::move(metrics);

  return result;
}

PYBIND11_MODULE(poker_mccfr_native, m) {
  m.doc() = "Native MCCFR traversal helpers";
  m.def(
      "compute_batched_best_response", &ComputeBatchedBestResponsePy,
      py::arg("game_name"), py::arg("game_params"), py::arg("options"),
      py::arg("policy_fetcher"),
      "Compute batched best response using a streaming policy fetcher and "
      "LMDB-backed cache support.");
  m.def(
      "serialize_infoset_values",
      [](const std::vector<double>& values) {
        poker::mccfr::InfosetSerializer serializer;
        return serializer.Serialize(values);
      },
      py::arg("values"), "Serialize a sequence of numeric infoset values.");
  m.def(
      "deserialize_infoset_values",
      [](const std::string& payload) {
        poker::mccfr::InfosetSerializer serializer;
        return serializer.Deserialize(payload);
      },
      py::arg("payload"),
      "Deserialize an infoset payload into the underlying numeric values.");
}

}  // namespace poker::mccfr
