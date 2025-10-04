#include <cassert>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <lmdb.h>

#include "poker/mccfr/cache/lmdb_cache.hpp"

namespace {

std::string MakeKeyString(const poker::mccfr::cache::CacheKey& key) {
    return key.scope + "|" + key.abstraction_id + "|" + key.player + "|" +
           key.street + "|" + key.bet_profile + "|" +
           std::to_string(key.iteration) + "|" + std::to_string(key.batch) +
           "|" + std::to_string(key.version);
}

std::string MakeTempPath() {
    namespace fs = std::filesystem;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    auto base = fs::temp_directory_path() / ("lmdb_cache_test_" + std::to_string(suffix));
    fs::create_directories(base.parent_path());
    return base.string();
}

void TamperRecord(const std::string& path, const poker::mccfr::cache::CacheKey& key) {
    MDB_env* env = nullptr;
    mdb_env_create(&env);
    mdb_env_set_mapsize(env, static_cast<size_t>(1ULL << 20));
    mdb_env_open(env, path.c_str(), MDB_NOSUBDIR, 0664);
    MDB_txn* txn = nullptr;
    mdb_txn_begin(env, nullptr, 0, &txn);
    MDB_dbi dbi;
    mdb_dbi_open(txn, nullptr, 0, &dbi);
    std::string serialized = MakeKeyString(key);
    MDB_val db_key;
    db_key.mv_data = serialized.data();
    db_key.mv_size = serialized.size();
    MDB_val db_value;
    if (mdb_get(txn, dbi, &db_key, &db_value) == MDB_SUCCESS) {
        std::string mutated(static_cast<const char*>(db_value.mv_data), db_value.mv_size);
        if (!mutated.empty()) {
            mutated.back() ^= 0xFF;
        }
        MDB_val new_value;
        new_value.mv_data = mutated.data();
        new_value.mv_size = mutated.size();
        mdb_put(txn, dbi, &db_key, &new_value, 0);
    }
    mdb_txn_commit(txn);
    mdb_env_close(env);
}

void MutateRecordVersion(const std::string& path,
                         const poker::mccfr::cache::CacheKey& key,
                         std::uint32_t new_version) {
    constexpr std::size_t kHeaderBytes = sizeof(std::uint32_t) * 3;
    MDB_env* env = nullptr;
    mdb_env_create(&env);
    mdb_env_set_mapsize(env, static_cast<size_t>(1ULL << 20));
    mdb_env_open(env, path.c_str(), MDB_NOSUBDIR, 0664);
    MDB_txn* txn = nullptr;
    mdb_txn_begin(env, nullptr, 0, &txn);
    MDB_dbi dbi;
    mdb_dbi_open(txn, nullptr, 0, &dbi);
    std::string serialized = MakeKeyString(key);
    MDB_val db_key;
    db_key.mv_data = serialized.data();
    db_key.mv_size = serialized.size();
    MDB_val db_value;
    if (mdb_get(txn, dbi, &db_key, &db_value) == MDB_SUCCESS &&
        db_value.mv_size >= kHeaderBytes) {
        std::string mutated(static_cast<const char*>(db_value.mv_data), db_value.mv_size);
        auto* header = reinterpret_cast<std::uint32_t*>(mutated.data());
        header[1] = new_version;
        MDB_val new_value;
        new_value.mv_data = mutated.data();
        new_value.mv_size = mutated.size();
        mdb_put(txn, dbi, &db_key, &new_value, 0);
    }
    mdb_txn_commit(txn);
    mdb_env_close(env);
}

void WriteLegacyRecord(const std::string& path,
                       const poker::mccfr::cache::CacheKey& key,
                       const std::string& payload) {
    MDB_env* env = nullptr;
    mdb_env_create(&env);
    mdb_env_set_mapsize(env, static_cast<size_t>(1ULL << 20));
    mdb_env_open(env, path.c_str(), MDB_NOSUBDIR, 0664);
    MDB_txn* txn = nullptr;
    mdb_txn_begin(env, nullptr, 0, &txn);
    MDB_dbi dbi;
    mdb_dbi_open(txn, nullptr, 0, &dbi);
    std::string serialized = MakeKeyString(key);
    MDB_val db_key;
    db_key.mv_data = serialized.data();
    db_key.mv_size = serialized.size();
    MDB_val db_value;
    db_value.mv_data = const_cast<char*>(payload.data());
    db_value.mv_size = payload.size();
    mdb_put(txn, dbi, &db_key, &db_value, 0);
    mdb_txn_commit(txn);
    mdb_env_close(env);
}

}  // namespace

int main() {
    using poker::mccfr::cache::CacheKey;
    using poker::mccfr::cache::CreateLMDBCache;
    using poker::mccfr::cache::LMDBCache;
    using poker::mccfr::cache::LMDBOptions;

    const std::string path = MakeTempPath();
    LMDBOptions options{.path = path, .map_size_bytes = 1ULL << 20, .readonly = false};
    auto cache = CreateLMDBCache(options);
    CacheKey key{
        .scope = "unit",
        .abstraction_id = "test",
        .player = "0",
        .street = "flop",
        .bet_profile = "default",
        .iteration = 42,
        .batch = 0,
        .version = 1,
    };

    cache->Insert(key, "payload_alpha");
    std::string payload;
    bool found = cache->Lookup(key, &payload);
    assert(found);
    assert(payload == "payload_alpha");

    MutateRecordVersion(path, key, /*new_version=*/3);
    bool threw_version = false;
    try {
        cache->Lookup(key, &payload);
    } catch (const std::runtime_error&) {
        threw_version = true;
    }
    assert(threw_version);

    cache.reset();
    cache = CreateLMDBCache(options);
    cache->Insert(key, "payload_alpha");

    TamperRecord(path, key);
    bool threw_crc = false;
    try {
        cache->Lookup(key, &payload);
    } catch (const std::runtime_error&) {
        threw_crc = true;
    }
    assert(threw_crc);

    cache.reset();
    cache = CreateLMDBCache(options);
    cache->Insert(key, "payload_alpha");

    CacheKey legacy_key{
        .scope = "legacy",
        .abstraction_id = "test",
        .player = "1",
        .street = "turn",
        .bet_profile = "default",
        .iteration = 1,
        .batch = 0,
        .version = 0,
    };
    cache.reset();
    WriteLegacyRecord(path, legacy_key, "legacy_payload");
    cache = CreateLMDBCache(options);
    bool found_legacy = cache->Lookup(legacy_key, &payload);
    assert(found_legacy);
    assert(payload == "legacy_payload");
    cache->Flush();

    return 0;
}
