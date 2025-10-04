#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "poker/mccfr/infoset_serializer.hpp"

int main() {
    poker::mccfr::InfosetSerializer serializer;
    const std::vector<double> values = {0.5, -1.0, 3.25};
    auto encoded = serializer.Serialize(values);
    auto decoded = serializer.Deserialize(encoded);
    assert(decoded.size() == values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        assert(std::abs(decoded[i] - values[i]) < 1e-9);
    }

    bool raised = false;
    try {
        serializer.Deserialize("");
    } catch (const std::runtime_error&) {
        raised = true;
    }
    assert(raised);
    return 0;
}
