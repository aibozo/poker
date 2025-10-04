#include "poker/mccfr/infoset_serializer.hpp"

#include <sstream>
#include <stdexcept>

namespace poker::mccfr {

namespace {

constexpr char kDelimiter = ',';

}  // namespace

std::string InfosetSerializer::Serialize(const std::vector<double>& values) const {
    std::ostringstream oss;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            oss << kDelimiter;
        }
        oss << values[i];
    }
    return oss.str();
}

std::vector<double> InfosetSerializer::Deserialize(std::string_view payload) const {
    if (payload.empty()) {
        throw std::runtime_error("empty infoset payload");
    }
    std::vector<double> values;
    std::istringstream ss{std::string(payload)};
    std::string token;
    while (std::getline(ss, token, kDelimiter)) {
        if (token.empty()) {
            throw std::runtime_error("invalid infoset payload");
        }
        values.push_back(std::stod(token));
    }
    return values;
}

}  // namespace poker::mccfr
