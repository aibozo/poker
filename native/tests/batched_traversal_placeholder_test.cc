#include <cassert>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/policy.h"
#include "poker/mccfr/batched_traversal.hpp"

namespace {

std::unordered_map<std::string, open_spiel::ActionsAndProbs> BuildUniformPolicy(
    const open_spiel::Game& game) {
    std::unordered_map<std::string, open_spiel::ActionsAndProbs> policy_table;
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

        const std::string info_state = state->InformationStateString(player);
        policy_table[info_state] = std::move(entries);
    }

    return policy_table;
}

}  // namespace

int main() {
    std::shared_ptr<const open_spiel::Game> game =
        open_spiel::LoadGame("kuhn_poker");

    const auto policy_table = BuildUniformPolicy(*game);
    open_spiel::TabularPolicy tabular_policy(policy_table);
    poker::mccfr::BatchedTraversalConfig config;
    config.num_threads = 1;
    const auto result =
        poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, config);

    assert(result.player_deltas.size() == static_cast<std::size_t>(game->NumPlayers()));
    for (const auto& delta : result.player_deltas) {
        assert(delta.player >= 0 && delta.player < game->NumPlayers());
        assert(std::isfinite(delta.delta));
    }
    assert(result.exploitability >= 0.0);
    assert(!result.best_response_actions.empty());
    const auto& player_actions = result.best_response_actions.begin()->second;
    assert(!player_actions.empty());
    const auto& cf_map = result.counterfactual_reach.begin()->second;
    assert(!cf_map.empty());
    const auto& value_map = result.best_response_action_values.begin()->second;
    assert(value_map.size() == player_actions.size());
    return 0;
}
