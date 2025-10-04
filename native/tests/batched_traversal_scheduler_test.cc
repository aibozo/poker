#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "open_spiel/game_parameters.h"
#include "open_spiel/policy.h"
#include "open_spiel/spiel.h"
#include "poker/mccfr/batched_traversal.hpp"

namespace {

std::unordered_map<std::string, open_spiel::ActionsAndProbs> BuildUniformPolicy(
    const open_spiel::Game& game) {
  std::unordered_map<std::string, open_spiel::ActionsAndProbs> table;
  std::vector<std::unique_ptr<open_spiel::State>> stack;
  stack.emplace_back(game.NewInitialState());

  while (!stack.empty()) {
    std::unique_ptr<open_spiel::State> state = std::move(stack.back());
    stack.pop_back();

    if (state->IsTerminal()) {
      continue;
    }

    if (state->IsChanceNode()) {
      for (const auto& outcome : state->ChanceOutcomes()) {
        auto child = state->Clone();
        child->ApplyAction(outcome.first);
        stack.push_back(std::move(child));
      }
      continue;
    }

    const int player = state->CurrentPlayer();
    if (player < 0) {
      continue;
    }

    const std::vector<open_spiel::Action> legal = state->LegalActions();
    if (legal.empty()) {
      continue;
    }

    const double prob = 1.0 / static_cast<double>(legal.size());
    open_spiel::ActionsAndProbs entries;
    entries.reserve(legal.size());
    for (const open_spiel::Action action : legal) {
      entries.emplace_back(action, prob);
      auto child = state->Clone();
      child->ApplyAction(action);
      stack.push_back(std::move(child));
    }

    table[state->InformationStateString(player)] = std::move(entries);
  }

  return table;
}

}  // namespace

int main() {
  std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("kuhn_poker");
  const auto policy_table = BuildUniformPolicy(*game);
  open_spiel::TabularPolicy tabular_policy(policy_table);

  poker::mccfr::BatchedTraversalConfig config;
  config.target_batch_size = 1;
  config.chunk_limit = 4;
  config.num_threads = 8;
  config.max_subtree_depth = 1;
  config.max_queue_depth = 32;
  config.min_queue_depth = 0;
  config.scheduler_tick_ms = 0.1;
  config.cpu_target_util = 0.9;
  config.reduction_threshold = 8;

  const poker::mccfr::BatchedTraversalResult result =
      poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, config);

  if (result.telemetry.infosets_processed == 0) {
    std::cerr << "kuhn infosets_processed == 0" << std::endl;
    return 1;
  }

  if (result.telemetry.worker_util_mean < 0.25) {
    std::cerr << "kuhn worker_util_mean=" << result.telemetry.worker_util_mean
              << std::endl;
    return 1;
  }

  if (result.telemetry.queue_depth_mean < 0.4) {
    std::cerr << "kuhn queue_depth_mean=" << result.telemetry.queue_depth_mean
              << std::endl;
    return 1;
  }

  if (result.telemetry.batches_enqueued < 2) {
    std::cerr << "kuhn batches_enqueued=" << result.telemetry.batches_enqueued
              << std::endl;
    return 1;
  }

  // Universal poker smoke: ensure scheduler keeps threads fed without
  // triggering throttling under the new heuristics.
  open_spiel::GameParameters params;
  params["betting"] = open_spiel::GameParameter(std::string("nolimit"));
  params["bettingAbstraction"] =
      open_spiel::GameParameter(std::string("fcpa"));
  params["numPlayers"] = open_spiel::GameParameter(2);
  params["numRounds"] = open_spiel::GameParameter(2);
  params["blind"] = open_spiel::GameParameter(std::string("1 2"));
  params["stack"] = open_spiel::GameParameter(std::string("24 24"));
  params["firstPlayer"] = open_spiel::GameParameter(std::string("1 1"));
  params["maxRaises"] = open_spiel::GameParameter(std::string("0 0"));
  params["numSuits"] = open_spiel::GameParameter(2);
  params["numRanks"] = open_spiel::GameParameter(3);
  params["numHoleCards"] = open_spiel::GameParameter(2);
  params["numBoardCards"] = open_spiel::GameParameter(std::string("0 2"));

  std::shared_ptr<const open_spiel::Game> universal =
      open_spiel::LoadGame("universal_poker", params);
  const auto universal_policy_table = BuildUniformPolicy(*universal);
  open_spiel::TabularPolicy universal_policy(universal_policy_table);

  poker::mccfr::BatchedTraversalConfig universal_config;
  universal_config.target_batch_size = 32;
  universal_config.chunk_limit = 256;
  universal_config.num_threads = 8;
  universal_config.max_subtree_depth = 3;
  universal_config.max_queue_depth = 256;
  universal_config.min_queue_depth = 0;
  universal_config.scheduler_tick_ms = 0.0;  // Use adaptive default.
  universal_config.cpu_target_util = 0.9;
  universal_config.max_queue_wait_ms = 0.5;
  universal_config.reduction_threshold = 0;

  const poker::mccfr::BatchedTraversalResult universal_result =
      poker::mccfr::ComputeBatchedBestResponse(
          *universal, universal_policy, universal_config);

  if (universal_result.telemetry.infosets_processed < 200) {
    std::cerr << "universal infosets_processed="
              << universal_result.telemetry.infosets_processed << std::endl;
    return 1;
  }

  if (universal_result.telemetry.throttle_events != 0) {
    std::cerr << "universal throttle_events="
              << universal_result.telemetry.throttle_events << std::endl;
    return 1;
  }

  if (universal_result.telemetry.queue_depth_mean < 1.0) {
    std::cerr << "universal queue_depth_mean="
              << universal_result.telemetry.queue_depth_mean << std::endl;
    return 1;
  }

  if (universal_result.telemetry.worker_util_mean < 0.2) {
    std::cerr << "universal worker_util_mean="
              << universal_result.telemetry.worker_util_mean << std::endl;
    return 1;
  }

  return 0;
}
