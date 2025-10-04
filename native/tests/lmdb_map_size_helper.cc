#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include <lmdb.h>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: helper PATH MAP_BYTES KEY_BYTES VALUE_BYTES\n";
        return 2;
    }
    std::filesystem::path path = argv[1];
    const auto map_bytes = static_cast<size_t>(std::strtoull(argv[2], nullptr, 10));
    const auto key_bytes = static_cast<size_t>(std::strtoull(argv[3], nullptr, 10));
    const auto value_bytes = static_cast<size_t>(std::strtoull(argv[4], nullptr, 10));

    std::filesystem::create_directories(path);

    MDB_env* env = nullptr;
    mdb_env_create(&env);
    mdb_env_set_mapsize(env, map_bytes);
    mdb_env_open(env, path.c_str(), MDB_NOSUBDIR, 0664);

    MDB_txn* txn = nullptr;
    int rc = mdb_txn_begin(env, nullptr, 0, &txn);
    if (rc != MDB_SUCCESS) {
        std::cerr << "txn begin fail\n";
        return 2;
    }
    MDB_dbi dbi;
    mdb_dbi_open(txn, nullptr, 0, &dbi);

    std::string key(key_bytes, 'k');
    std::string value(value_bytes, 'v');
    MDB_val mdb_key{key.size(), key.data()};
    MDB_val mdb_val{value.size(), value.data()};
    rc = mdb_put(txn, dbi, &mdb_key, &mdb_val, 0);
    if (rc == MDB_MAP_FULL) {
        std::cout << "MAP_FULL\n";
        mdb_txn_abort(txn);
        mdb_env_close(env);
        return 1;
    }
    if (rc != MDB_SUCCESS) {
        std::cerr << "put fail\n";
        return 2;
    }
    mdb_txn_commit(txn);
    mdb_env_close(env);
    std::cout << "OK\n";
    return 0;
}

