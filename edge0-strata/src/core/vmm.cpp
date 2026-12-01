#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool entry = false;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// The entry points, resolved once and without a device: a query (vmm_available from argument parsing) must not pick
// the card the ranges will live on.  Never destroyed: the K/V pools and the cache release their chunks from static
// destructors at exit.
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        a.entry = resolve("cuDeviceGetAttribute", a.attr) &&
                  resolve("cuMemGetAllocationGranularity", a.granularity) &&
                  resolve("cuMemAddressReserve", a.reserve) && resolve("cuMemAddressFree", a.free_va) &&
                  resolve("cuMemCreate", a.create) && resolve("cuMemRelease", a.release) &&
                  resolve("cuMemMap", a.map) && resolve("cuMemUnmap", a.unmap) &&
                  resolve("cuMemSetAccess", a.access);
    });
    return a;
}

// The device the ranges live on, and its granularity: the first call that touches device memory picks it, so a
// cuMemCreate / cuMemSetAccess always targets the card the reservation serves.  A later call on another card is
// refused rather than mapped there.
struct Device {
    int id = -1;
    uint64_t gran = 0;
};
Device& bound() {
    static Device& d = *new Device;
    return d;
}

int current_device() {
    int id = -1;
    if (cudaGetDevice(&id) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return id;
}

// `id` supports virtual memory, and its granularity (2 MiB on every card seen so far).
bool probe(int id, uint64_t& gran) {
    const Api& a = api();
    if (!a.entry) return false;
    int vmm = 0;
    if (a.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) id) != CUDA_SUCCESS || !vmm)
        return false;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = id;
    size_t g = 0;
    if (a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return false;
    gran = g;
    return true;
}

// Binds the ranges to the current device on the first mapping call, then refuses a call from another one: the
// addresses and the physical chunks belong to a single card.
bool bind_device() {
    const int id = current_device();
    if (id < 0) return false;
    Device& d = bound();
    if (d.id < 0) {
        uint64_t gran = 0;
        if (!probe(id, gran)) return false;
        d.id = id;
        d.gran = gran;
        return true;
    }
    if (d.id != id) {
        static bool said = false;   // one line: a mis-routed call would repeat
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "strata: virtual memory: the ranges live on device %d and this call runs on device %d: it "
                         "cannot map them\n",
                         d.id, id);
        }
        return false;
    }
    return true;
}

}  // namespace

bool vmm_available() {
    const int id = current_device();
    if (id < 0) return false;
    if (bound().id >= 0) return bound().id == id;   // the ranges are on one card: no other one can see them
    uint64_t gran = 0;
    return probe(id, gran);
}

uint64_t vmm_granularity() {
    if (bound().id >= 0) return bound().gran;
    const int id = current_device();
    uint64_t gran = 0;
    return id >= 0 && probe(id, gran) ? gran : 0;
}

VmmChunk vmm_chunk_new() {
    if (!bind_device()) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = bound().id;
    CUmemGenericAllocationHandle h = 0;
    if (api().create(&h, (size_t) bound().gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    const Api& a = api();
    if (a.entry) a.release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (!bind_device() || bytes == 0) return false;
    const Api& a = api();
    const uint64_t gran = bound().gran;
    const uint64_t n = (bytes + gran - 1) / gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * bound().gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    const uint64_t gran = bound().gran;
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    const uint64_t gran = bound().gran;
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = bound().id;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * gran), (size_t) ((uint64_t) (hi - lo) * gran), &d, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const uint64_t gran = bound().gran;
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Device {
    int id = -1;
    uint64_t gran = 0;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
bool hip_vmm_enabled() {
    const char* off = std::getenv("STRATA_HIP_VMM");
    return off == nullptr || off[0] != '0';
}
// never destroyed: the K/V pools and the cache release their chunks from static destructors
Device& bound() {
    static Device& d = *new Device;
    return d;
}
int current_device() {
    int id = -1;
    if (hipGetDevice(&id) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    return id;
}
// `id` supports virtual memory, and its granularity (2 MiB on every card seen so far).
bool probe(int id, uint64_t& gran) {
    if (!hip_vmm_enabled()) return false;
    int vmm = 0;
    if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, id) != hipSuccess || !vmm) {
        (void) hipGetLastError();
        return false;
    }
    const hipMemAllocationProp prop = alloc_prop(id);
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
        (void) hipGetLastError();
        return false;
    }
    // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of
    // the minimum)
    const uint64_t want = 2ull << 20;
    gran = g >= want ? g : (want + g - 1) / g * g;
    return true;
}
// Binds the ranges to the current device on the first mapping call, then refuses a call from another one: the
// addresses and the physical chunks belong to a single card.
bool bind_device() {
    const int id = current_device();
    if (id < 0) return false;
    Device& d = bound();
    if (d.id < 0) {
        uint64_t gran = 0;
        if (!probe(id, gran)) return false;
        d.id = id;
        d.gran = gran;
        return true;
    }
    if (d.id != id) {
        static bool said = false;   // one line: a mis-routed call would repeat
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "strata: HIP virtual memory: the ranges live on device %d and this call runs on device %d: it "
                         "cannot map them\n",
                         d.id, id);
        }
        return false;
    }
    return true;
}
}  // namespace

bool vmm_available() {
    const int id = current_device();
    if (id < 0) return false;
    if (bound().id >= 0) return bound().id == id;   // the ranges are on one card: no other one can see them
    uint64_t gran = 0;
    return probe(id, gran);
}
uint64_t vmm_granularity() {
    if (bound().id >= 0) return bound().gran;
    const int id = current_device();
    uint64_t gran = 0;
    return id >= 0 && probe(id, gran) ? gran : 0;
}

VmmChunk vmm_chunk_new() {
    if (!bind_device()) return 0;
    const hipMemAllocationProp prop = alloc_prop(bound().id);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) bound().gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (!bind_device() || bytes == 0) return false;
    const uint64_t gran = bound().gran;
    const uint64_t n = (bytes + gran - 1) / gran;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * bound().gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const uint64_t gran = bound().gran;
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const uint64_t gran = bound().gran;
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = bound().id;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * gran), (size_t) ((uint64_t) (hi - lo) * gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const uint64_t gran = bound().gran;
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
