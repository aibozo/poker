#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/policy.h"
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

bool ActionsAndProbsApproxEqual(const open_spiel::ActionsAndProbs& lhs,
                                const open_spiel::ActionsAndProbs& rhs,
                                double tol = 1e-9) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].first != rhs[i].first) {
            return false;
        }
        if (std::fabs(lhs[i].second - rhs[i].second) > tol) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::shared_ptr<const open_spiel::Game> game =
        open_spiel::LoadGame("kuhn_poker");
    const auto policy_table = BuildUniformPolicy(*game);
    open_spiel::TabularPolicy tabular_policy(policy_table);

    poker::mccfr::BatchedTraversalConfig config_single;
    config_single.target_batch_size = 4;
    config_single.chunk_limit = 8;
    config_single.num_threads = 1;

    const poker::mccfr::BatchedTraversalResult single_thread_result =
        poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, config_single);

    poker::mccfr::BatchedTraversalConfig config_multi = config_single;
    config_multi.num_threads = 4;
    config_multi.target_batch_size =
        config_single.target_batch_size * config_multi.num_threads;

    const poker::mccfr::BatchedTraversalResult multi_thread_result =
        poker::mccfr::ComputeBatchedBestResponse(*game, tabular_policy, config_multi);

    const double tol = 1e-9;
    if (single_thread_result.player_deltas.size() !=
        multi_thread_result.player_deltas.size()) {
        std::cerr << "player delta size mismatch" << std::endl;
        return 1;
    }
    for (std::size_t i = 0; i < single_thread_result.player_deltas.size(); ++i) {
        const auto& lhs = single_thread_result.player_deltas[i];
        const auto& rhs = multi_thread_result.player_deltas[i];
        if (lhs.player != rhs.player) {
            std::cerr << "player mismatch idx=" << i << std::endl;
            return 1;
        }
        if (std::fabs(lhs.best_response_value - rhs.best_response_value) > tol) {
            std::cerr << "best_response_value mismatch idx=" << i << std::endl;
            return 1;
        }
        if (std::fabs(lhs.on_policy_value - rhs.on_policy_value) > tol) {
            std::cerr << "on_policy_value mismatch idx=" << i << std::endl;
            return 1;
        }
        if (std::fabs(lhs.delta - rhs.delta) > tol) {
            std::cerr << "delta mismatch idx=" << i << std::endl;
            return 1;
        }
    }

    const auto& single_actions = single_thread_result.best_response_actions;
    const auto& multi_actions = multi_thread_result.best_response_actions;
    auto dump_actions = [](const auto& actions) {
        for (const auto& [player, action_map] : actions) {
            std::cerr << "player " << player << " actions:\n";
            for (const auto& [info_state, action] : action_map) {
                std::cerr << "  " << info_state << " -> " << action << "\n";
            }
        }
    };
    if (single_actions.size() != multi_actions.size()) {
        std::cerr << "best_response_actions size mismatch" << std::endl;
        return 1;
    }
    for (const auto& [player, action_map] : single_actions) {
        const auto multi_iter = multi_actions.find(player);
        if (multi_iter == multi_actions.end()) {
            std::cerr << "missing player in multi actions" << std::endl;
            dump_actions(single_actions);
            dump_actions(multi_actions);
            return 1;
        }
        if (action_map.size() != multi_iter->second.size()) {
            std::cerr << "action map size mismatch" << std::endl;
            dump_actions(single_actions);
            dump_actions(multi_actions);
            return 1;
        }
        for (const auto& [info_state, action] : action_map) {
            const auto rhs = multi_iter->second.find(info_state);
            if (rhs == multi_iter->second.end()) {
                std::cerr << "missing info_state in multi actions" << std::endl;
                dump_actions(single_actions);
                dump_actions(multi_actions);
                return 1;
            }
            if (rhs->second != action) {
                std::cerr << "action mismatch for info_state " << info_state
                          << " single=" << action
                          << " multi=" << rhs->second << std::endl;
                const double single_value =
                    single_thread_result.best_response_action_values
                        .at(player)
                        .at(info_state);
                const double multi_value =
                    multi_thread_result.best_response_action_values
                        .at(player)
                        .at(info_state);
                std::cerr << "  single value=" << single_value
                          << " multi value=" << multi_value << std::endl;
                dump_actions(single_actions);
                dump_actions(multi_actions);
                return 1;
            }
        }
    }

    const auto& single_cf = single_thread_result.counterfactual_reach;
    const auto& multi_cf = multi_thread_result.counterfactual_reach;
    if (single_cf.size() != multi_cf.size()) {
        std::cerr << "cf size mismatch" << std::endl;
        return 1;
    }
    for (const auto& [player, cf_map] : single_cf) {
        const auto rhs_player = multi_cf.find(player);
        if (rhs_player == multi_cf.end()) {
            std::cerr << "missing player in cf" << std::endl;
            return 1;
        }
        if (cf_map.size() != rhs_player->second.size()) {
            std::cerr << "cf map size mismatch" << std::endl;
            return 1;
        }
        for (const auto& [info_state, value] : cf_map) {
            const auto rhs = rhs_player->second.find(info_state);
            if (rhs == rhs_player->second.end()) {
                std::cerr << "missing info_state in cf" << std::endl;
                return 1;
            }
            if (std::fabs(value - rhs->second) > tol) {
                std::cerr << "cf mismatch for info_state" << std::endl;
                return 1;
            }
        }
    }

    const auto& single_values = single_thread_result.best_response_action_values;
    const auto& multi_values = multi_thread_result.best_response_action_values;
    if (single_values.size() != multi_values.size()) {
        std::cerr << "value size mismatch" << std::endl;
        return 1;
    }
    for (const auto& [player, value_map] : single_values) {
        const auto rhs_player = multi_values.find(player);
        if (rhs_player == multi_values.end()) {
            std::cerr << "missing player in values" << std::endl;
            return 1;
        }
        if (value_map.size() != rhs_player->second.size()) {
            std::cerr << "value map size mismatch" << std::endl;
            return 1;
        }
        for (const auto& [info_state, value] : value_map) {
            const auto rhs = rhs_player->second.find(info_state);
            if (rhs == rhs_player->second.end()) {
                std::cerr << "missing info_state in values" << std::endl;
                return 1;
            }
            if (std::fabs(value - rhs->second) > tol) {
                std::cerr << "value mismatch for info_state" << std::endl;
                return 1;
            }
        }
    }

    const auto& single_policies = single_thread_result.cached_policies;
    const auto& multi_policies = multi_thread_result.cached_policies;
    if (single_policies.size() != multi_policies.size()) {
        return 1;
    }
    for (const auto& [player, policy_map] : single_policies) {
        const auto rhs_player = multi_policies.find(player);
        if (rhs_player == multi_policies.end()) {
            return 1;
        }
        if (policy_map.size() != rhs_player->second.size()) {
            return 1;
        }
        for (const auto& [info_state, actions] : policy_map) {
            const auto rhs = rhs_player->second.find(info_state);
            if (rhs == rhs_player->second.end()) {
                return 1;
            }
            if (!ActionsAndProbsApproxEqual(actions, rhs->second)) {
                return 1;
            }
        }
    }

    return 0;
}
