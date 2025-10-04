#include <cassert>

#include "poker/mccfr/placeholder.h"
#include "poker/mccfr/cache.hpp"

int main() {
    // Basic smoke test ensures the native library links correctly.
    auto* cache = poker::mccfr::cache::CreateNullCache();
    std::string payload;
    poker::mccfr::cache::CacheKey key{
        .scope = "test",
        .abstraction_id = "test",
        .player = "0",
        .street = "preflop",
        .bet_profile = "default",
    };
    assert(!cache->Lookup(key, &payload));
    cache->Insert(key, "value");
    cache->Flush();
    return poker::mccfr::placeholder_version() == 0 ? 0 : 1;
}
