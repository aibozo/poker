#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace poker::mccfr {

class InfosetSerializer {
   public:
    std::string Serialize(const std::vector<double>& values) const;
    std::vector<double> Deserialize(std::string_view payload) const;
};

}  // namespace poker::mccfr

