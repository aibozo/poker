#include "poker/mccfr/cache/lmdb_cache.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <mutex>

#include <zlib.h>

namespace poker::mccfr::cache {

namespace {

struct MDBDeleter {
    void operator()(MDB_env* env) const {
        if (env) {
            mdb_env_close(env);
        }
    }
};

class Txn {
   public:
    Txn(MDB_env* env, unsigned int flags) : env_(env) {
        if (mdb_txn_begin(env_, nullptr, flags, &txn_) != MDB_SUCCESS) {
            txn_ = nullptr;
        }
    }

    ~Txn() {
        if (txn_) {
            mdb_txn_abort(txn_);
        }
    }

    MDB_txn* get() const { return txn_; }
    MDB_txn* release() {
        MDB_txn* tmp = txn_;
        txn_ = nullptr;
        return tmp;
    }

   private:
    MDB_env* env_;
    MDB_txn* txn_;
};

constexpr std::uint32_t kRecordMagic = 0x4d434352;  // 'MCCR'

void ThrowOnError(int rc, const char* msg) {
    if (rc != MDB_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": " + mdb_strerror(rc));
    }
}

std::string EncodePayload(std::string_view payload, std::uint32_t version) {
    const std::uint32_t crc =
        crc32(0, reinterpret_cast<const Bytef*>(payload.data()), payload.size());
    const std::size_t header_bytes = sizeof(std::uint32_t) * 3;
    std::string record;
    record.resize(header_bytes + payload.size());
    std::uint32_t* header = reinterpret_cast<std::uint32_t*>(record.data());
    header[0] = kRecordMagic;
    header[1] = version;
    header[2] = crc;
    std::memcpy(record.data() + header_bytes, payload.data(), payload.size());
    return record;
}

bool DecodePayload(std::string_view record,
                   std::uint32_t expected_version,
                   std::string* payload_out) {
    const std::size_t header_bytes = sizeof(std::uint32_t) * 3;
    if (record.size() < header_bytes) {
        return false;  // Legacy payload without header.
    }
    const auto* header = reinterpret_cast<const std::uint32_t*>(record.data());
    if (header[0] != kRecordMagic) {
        return false;  // Legacy payload without header.
    }
    const std::uint32_t version = header[1];
    if (version != expected_version) {
        throw std::runtime_error("LMDB cache record version mismatch");
    }
    const std::string_view payload =
        record.substr(header_bytes, record.size() - header_bytes);
    const std::uint32_t crc = header[2];
    const std::uint32_t computed =
        crc32(0, reinterpret_cast<const Bytef*>(payload.data()), payload.size());
    if (crc != computed) {
        throw std::runtime_error("LMDB cache record checksum mismatch");
    }
    payload_out->assign(payload.begin(), payload.end());
    return true;
}

}  // namespace

LMDBCache::LMDBCache(const LMDBOptions& options) : readonly_(options.readonly) {
    ThrowOnError(mdb_env_create(&env_), "mdb_env_create");
    ThrowOnError(mdb_env_set_mapsize(env_, static_cast<size_t>(options.map_size_bytes)), "mdb_env_set_mapsize");
    unsigned int env_flags = readonly_ ? MDB_RDONLY | MDB_NOSUBDIR : MDB_NOSUBDIR;
    ThrowOnError(mdb_env_open(env_, options.path.c_str(), env_flags, 0664), "mdb_env_open");
    Txn txn(env_, readonly_ ? MDB_RDONLY : 0);
    if (!txn.get()) {
        throw std::runtime_error("mdb_txn_begin failed");
    }
    ThrowOnError(mdb_dbi_open(txn.get(), nullptr, 0, &dbi_), "mdb_dbi_open");
    ThrowOnError(mdb_txn_commit(txn.release()), "mdb_txn_commit");
}

LMDBCache::~LMDBCache() {
    if (env_) {
        mdb_env_close(env_);
        env_ = nullptr;
    }
}

std::string LMDBCache::SerializeKey(const CacheKey& key) const {
    return key.scope + "|" + key.abstraction_id + "|" + key.player + "|" + key.street + "|" +
           key.bet_profile + "|" + std::to_string(key.iteration) + "|" +
           std::to_string(key.batch) + "|" + std::to_string(key.version);
}

bool LMDBCache::Lookup(const CacheKey& key, std::string* payload) const {
    std::lock_guard<std::mutex> lock(mutex_);
    Txn txn(env_, MDB_RDONLY);
    if (!txn.get()) {
        throw std::runtime_error("mdb_txn_begin lookup failed");
    }
    MDB_val mdb_key;
    MDB_val mdb_value;
    std::string serialized = SerializeKey(key);
    mdb_key.mv_size = serialized.size();
    mdb_key.mv_data = const_cast<char*>(serialized.data());
    int rc = mdb_get(txn.get(), dbi_, &mdb_key, &mdb_value);
    if (rc == MDB_NOTFOUND) {
        return false;
    }
    ThrowOnError(rc, "mdb_get");
    std::string_view raw(static_cast<const char*>(mdb_value.mv_data),
                         mdb_value.mv_size);
    std::string decoded;
    if (DecodePayload(raw, static_cast<std::uint32_t>(key.version), &decoded)) {
        payload->assign(decoded.begin(), decoded.end());
    } else {
        payload->assign(raw.begin(), raw.end());
    }
    ThrowOnError(mdb_txn_commit(txn.release()), "mdb_txn_commit lookup");
    return true;
}

void LMDBCache::Insert(const CacheKey& key, const std::string& payload) {
    if (readonly_) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    Txn txn(env_, 0);
    if (!txn.get()) {
        throw std::runtime_error("mdb_txn_begin insert failed");
    }
    MDB_val mdb_key;
    MDB_val mdb_value;
    std::string serialized = SerializeKey(key);
    mdb_key.mv_size = serialized.size();
    mdb_key.mv_data = const_cast<char*>(serialized.data());
    const std::string encoded =
        EncodePayload(payload, static_cast<std::uint32_t>(key.version));
    mdb_value.mv_size = encoded.size();
    mdb_value.mv_data = const_cast<char*>(encoded.data());
    ThrowOnError(mdb_put(txn.get(), dbi_, &mdb_key, &mdb_value, 0), "mdb_put");
    ThrowOnError(mdb_txn_commit(txn.release()), "mdb_txn_commit insert");
}

void LMDBCache::Flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (env_ != nullptr) {
        mdb_env_sync(env_, 1);
    }
}

std::unique_ptr<CacheHandle> CreateLMDBCache(const LMDBOptions& options) {
    return std::make_unique<LMDBCache>(options);
}

}  // namespace poker::mccfr::cache
