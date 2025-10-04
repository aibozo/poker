#include "poker/mccfr/cache.hpp"

namespace poker::mccfr::cache {

namespace {

class NullCache : public CacheHandle {
   public:
    bool Lookup(const CacheKey&, std::string*) const override { return false; }
    void Insert(const CacheKey&, const std::string&) override {}
    void Flush() override {}
};

}  // namespace

CacheHandle* CreateNullCache() {
    static NullCache instance;
    return &instance;
}

}  // namespace poker::mccfr::cache
