#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <string>

int main() {
    namespace fs = std::filesystem;
    auto dir = fs::temp_directory_path() /
               ("lmdb_map_size_" + std::to_string(std::rand()));
    std::string command = std::string("./mccfr_lmdb_map_size_helper ") + dir.string() +
                          " 65536 16 262144";
    int rc = std::system(command.c_str());
    assert(rc != 0);
    return 0;
}

