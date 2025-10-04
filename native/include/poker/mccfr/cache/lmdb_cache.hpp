#pragma once

#include "poker/mccfr/cache.hpp"

#include <lmdb.h>
#include <memory>
#include <mutex>
#include <string>

namespace poker::mccfr::cache {

struct LMDBOptions {
    std::string path;
    std::size_t map_size_bytes{1ULL << 30};  // 1 GB default
    bool readonly{false};
};

class LMDBCache final : public CacheHandle {
   public:
    explicit LMDBCache(const LMDBOptions& options);
    ~LMDBCache() override;

    bool Lookup(const CacheKey& key, std::string* payload) const override;
    void Insert(const CacheKey& key, const std::string& payload) override;
    void Flush() override;

   private:
    std::string SerializeKey(const CacheKey& key) const;

    MDB_env* env_{};
    MDB_dbi dbi_{};
    bool readonly_{false};
    mutable std::mutex mutex_;
};

std::unique_ptr<CacheHandle> CreateLMDBCache(const LMDBOptions& options);

}  // namespace poker::mccfr::cache
