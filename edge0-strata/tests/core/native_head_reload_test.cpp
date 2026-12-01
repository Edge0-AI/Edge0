// tests/core/native_head_reload_test.cpp - NativeHead through its own class: the reload of --prefill-head-alias.
//
// native_head_alias_test.cpp drives VmmBuffer, the contract the alias path needs; this drives the class the engine
// uses, on a synthetic GGUF (an "edge0" file whose metadata is the compiled geometry, and one Q5_K output.weight):
// the head loads, an unload frees its physical memory, and the reload returns to the same weights() - the address
// the verify windows' graphs captured - and uploads the file's bytes again.  Without virtual memory the head is a
// cudaMalloc block and a reload may move; the test then asserts only that it loads again, since the engine's guard
// turns a moved head into a clean restart.
#include "gguf_fixture.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-native-head-reload-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};
}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) {
        std::printf("native_head_reload_test: no CUDA device - skipped\n");
        return 0;
    }
    // one Q5_K block per row (256 inputs, 176 bytes of weights), 64 vocabulary rows
    const int n_in = 256, n_out = 64;
    const uint32_t q5_k = 13, seed = 7;
    const uint64_t weight_bytes = (uint64_t) n_out * 176;
    TempDir dir;
    const fs::path model = dir.path / "head.gguf";
    // "edge0" carries its geometry keys as optional overrides of the compiled geometry, so metadata alone opens;
    // output.weight is the only tensor NativeHead reads
    fixture::write(model, {fixture::str("general.architecture", "edge0")},
                   {{"output.weight", {(uint64_t) n_in, (uint64_t) n_out}, q5_k, seed}});
    const bool vmm = strata::core::vmm_available();
    std::vector<uint8_t> expected((size_t) weight_bytes);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = fixture::pattern(seed, i);

    strata::core::NativeHead head;
    std::string err;
    check(head.load({model.string()}, n_in, n_out, err), ("the head loads" + (err.empty() ? "" : ": " + err)).c_str());
    if (!head.loaded()) {
        std::printf("native_head_reload_test: FAILED\n");
        return 1;
    }
    const void* first = head.weights();
    check(head.weight_bytes() == weight_bytes, "the Q5_K weights are in place");
    // a reload is only as good as the bytes it puts back
    auto check_contents = [&](const char* what) {
        std::vector<uint8_t> back((size_t) weight_bytes);
        const bool copied = cudaMemcpy(back.data(), head.weights(), (size_t) weight_bytes, cudaMemcpyDeviceToHost) ==
                            cudaSuccess;
        check(copied && back == expected, what);
    };
    check_contents("the first load holds the file's bytes");

    head.unload();
    check(!head.loaded(), "the unload lends the head's physical memory");
    check(head.load({model.string()}, n_in, n_out, err), "the reload loads it again");
    if (!head.loaded()) {
        std::printf("native_head_reload_test: FAILED\n");
        return 1;
    }
    if (vmm) check(head.weights() == first, "the reload lands on the verify graphs' address");
    else check(head.weights() != nullptr, "no virtual memory: the reload may land elsewhere (the engine then restarts)");
    check_contents("the reloaded weights are the file's bytes again");

    head.unload();
    check(head.load({model.string()}, n_in, n_out, err), "a second lend and reload load it again");
    if (vmm && head.loaded()) check(head.weights() == first, "and land on the same address");
    if (head.loaded()) check_contents("the second reload's weights are the file's bytes again");
    check(cudaGetLastError() == cudaSuccess, "no CUDA error was left behind");
    std::printf("native_head_reload_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
