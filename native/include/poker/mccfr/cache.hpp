#pragma once

#include <cstdint>
#include <string>

namespace poker::mccfr::cache {

struct CacheKey {
    std::string scope{"default"};
    std::string abstraction_id;
    std::string player;
    std::string street;
    std::string bet_profile;
    std::uint64_t iteration{0};
    std::uint64_t batch{0};
    std::uint64_t version{1};
};

class CacheHandle {
   public:
    virtual ~CacheHandle() = default;

    virtual bool Lookup(const CacheKey& key, std::string* payload) const = 0;
    virtual void Insert(const CacheKey& key, const std::string& payload) = 0;
    virtual void Flush() = 0;
};

CacheHandle* CreateNullCache();

}  // namespace poker::mccfr::cache
