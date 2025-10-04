#include <cassert>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <vector>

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

void AssertPlayerDataEqual(
    const std::unordered_map<std::string, open_spiel::Action>& lhs,
    const std::unordered_map<std::string, open_spiel::Action>& rhs) {
    assert(lhs.size() == rhs.size());
    for (const auto& [info_state, action] : lhs) {
        auto it = rhs.find(info_state);
        assert(it != rhs.end());
        assert(it->second == action);
    }
}

void AssertDoubleMapEqual(
    const std::unordered_map<std::string, double>& lhs,
    const std::unordered_map<std::string, double>& rhs) {
    assert(lhs.size() == rhs.size());
    for (const auto& [info_state, value] : lhs) {
        auto it = rhs.find(info_state);
        assert(it != rhs.end());
        assert(std::fabs(it->second - value) < 1e-9);
    }
}

void AssertPolicyMapEqual(
    const std::unordered_map<std::string, open_spiel::ActionsAndProbs>& lhs,
    const std::unordered_map<std::string, open_spiel::ActionsAndProbs>& rhs) {
    assert(lhs.size() == rhs.size());
    for (const auto& [info_state, actions] : lhs) {
        auto it = rhs.find(info_state);
        assert(it != rhs.end());
        const auto& rhs_actions = it->second;
        assert(actions.size() == rhs_actions.size());
        for (std::size_t i = 0; i < actions.size(); ++i) {
            assert(actions[i].first == rhs_actions[i].first);
            assert(std::fabs(actions[i].second - rhs_actions[i].second) < 1e-9);
        }
    }
}

}  // namespace

int main() {
    std::shared_ptr<const open_spiel::Game> game =
        open_spiel::LoadGame("kuhn_poker");
    const auto policy_table = BuildUniformPolicy(*game);
    open_spiel::TabularPolicy tabular_policy(policy_table);

    poker::mccfr::BatchedTraversalConfig single;
    single.num_threads = 1;
    single.target_batch_size = 4;
    single.chunk_limit = 4;
    single.seed_base = 12345ULL;
    single.seed_stride = 7919ULL;
    single.reduction_threshold = 8;
    single.max_queue_wait_ms = 0.1;

    const auto single_result =
        poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, single);

    poker::mccfr::BatchedTraversalConfig multi = single;
    multi.num_threads = 4;
    multi.max_queue_depth = 32;
    multi.min_queue_depth = 4;
    multi.cpu_target_util = 0.9;

    const auto multi_result =
        poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, multi);

    assert(std::fabs(single_result.exploitability - multi_result.exploitability) < 1e-9);
    assert(single_result.player_deltas.size() == multi_result.player_deltas.size());
    for (std::size_t i = 0; i < single_result.player_deltas.size(); ++i) {
        const auto& lhs = single_result.player_deltas[i];
        const auto& rhs = multi_result.player_deltas[i];
        assert(lhs.player == rhs.player);
        assert(std::fabs(lhs.best_response_value - rhs.best_response_value) < 1e-9);
        assert(std::fabs(lhs.on_policy_value - rhs.on_policy_value) < 1e-9);
        assert(std::fabs(lhs.delta - rhs.delta) < 1e-9);
    }

    for (const auto& [player, actions] : single_result.best_response_actions) {
        auto it = multi_result.best_response_actions.find(player);
        assert(it != multi_result.best_response_actions.end());
        AssertPlayerDataEqual(actions, it->second);
    }

    for (const auto& [player, reach] : single_result.counterfactual_reach) {
        auto it = multi_result.counterfactual_reach.find(player);
        assert(it != multi_result.counterfactual_reach.end());
        AssertDoubleMapEqual(reach, it->second);
    }

    for (const auto& [player, values] : single_result.best_response_action_values) {
        auto it = multi_result.best_response_action_values.find(player);
        assert(it != multi_result.best_response_action_values.end());
        AssertDoubleMapEqual(values, it->second);
    }

    for (const auto& [player, policies] : single_result.cached_policies) {
        auto it = multi_result.cached_policies.find(player);
        assert(it != multi_result.cached_policies.end());
        AssertPolicyMapEqual(policies, it->second);
    }

    assert(single_result.telemetry.seed_checksum == multi_result.telemetry.seed_checksum);
    assert(single_result.telemetry.player_seed_checksums ==
           multi_result.telemetry.player_seed_checksums);

    return 0;
}

