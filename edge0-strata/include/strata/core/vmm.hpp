#pragma once
// CUDA virtual memory (the elastic K/V, --kv-grow; the output head under --prefill-head-alias): an address range
// reserved once, whose physical memory is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V
// pools grow with the context by taking chunks the expert cache gives up, and neither moves: every captured graph and
// stored pointer stays valid.  The driver calls are reached through the runtime's entry-point query, so nothing links
// the driver library.  HIP has the same calls (ROCm 6+, see vmm.cpp); Metal has none.

#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.  A query: it does not pick the device the ranges
/// live on (argument parsing asks before the engine has chosen its card).
bool vmm_available();
/// The chunk size on the current device (0 when not available); once a range is bound, its device's.
uint64_t vmm_granularity();
/// A new physical chunk on the device the ranges live on (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.  The device current at the first
    /// such call is the one every range then lives on: a later call on another refuses rather than map there.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

/// A buffer whose addresses are fixed for its whole life: `ensure` reserves them once, `map` takes physical memory
/// there, and `unmap` gives the physical memory back while the addresses stay reserved, so the next `map` returns the
/// same pointer.  A captured graph or a stored pointer survives an unmap/map pair.
///
/// That is what --prefill-head-alias needs: the head's VRAM is lent to the prompt path while a prompt is read, and the
/// verify windows' graphs hold the head's addresses from their capture.  With cudaMalloc the head may come back at
/// another address (any allocation in between, such as an elastic K/V growth, can take the freed block), and the
/// engine then refuses to run those graphs.  `ensure` returns false when the device has no virtual memory, or when its
/// reservation cannot be made: the caller then falls back to cudaMalloc, which keeps no address.
///
/// The address survives a lend; it does not survive a reserve: `ensure` with a size the reservation cannot hold grows
/// the range, and that frees the addresses first.  It therefore refuses while the buffer is mapped (the addresses are
/// then live: a captured graph, a stored pointer) and, once unmapped, the next `map` returns the new `base()`.
class VmmBuffer {
public:
    VmmBuffer() = default;
    ~VmmBuffer() { release(); }
    VmmBuffer(const VmmBuffer&) = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;

    /// Reserves whole chunks of addresses for `bytes`: on the first call, and again only when `bytes` no longer fits.
    /// The size cannot change while the buffer is mapped; a smaller `bytes` keeps the reservation and lowers what
    /// `map` maps and what `bytes()` reports.  False: no virtual memory, or the addresses could not be reserved.
    bool ensure(uint64_t bytes) {
        const uint64_t gran = vmm_granularity();
        if (gran == 0 || bytes == 0) return false;
        const uint64_t chunks = (bytes + gran - 1) / gran;
        if (mapped() && chunks != (uint64_t) chunks_) {
            // VmmRange::reserve starts by giving the addresses back, which would move base() under a captured graph:
            // the caller releases the buffer instead of resizing a live one.
            std::fprintf(stderr, "strata: VmmBuffer: refusing to resize a mapped buffer: its addresses are in use\n");
            return false;
        }
        if ((uint64_t) range_.chunks() < chunks && !range_.reserve(bytes)) return false;
        chunks_ = (int64_t) chunks;
        gran_ = gran;
        return true;
    }
    /// Maps the chunks `ensure` last asked for to new physical memory (the last chunk holds the remainder of `bytes`);
    /// false when it is not available (nothing stays mapped).
    bool map() {
        if (chunks_ <= 0 || chunks_ > range_.chunks()) return false;
        if (!range_.map_range(0, chunks_, [] { return VmmChunk(0); })) {
            unmap();
            return false;
        }
        return true;
    }
    /// Frees the physical memory and keeps the addresses; a no-op on an unmapped buffer.  A chunk the driver refuses
    /// to unmap stays mapped, and says so: the lend then gave back less VRAM than it should.
    void unmap() {
        for (int64_t i = 0; i < range_.chunks(); ++i) vmm_chunk_free(range_.unmap(i));
        if (const int64_t left = range_.mapped_count(); left != 0)
            std::fprintf(stderr, "strata: VmmBuffer: %lld chunk(s) stayed mapped: the lend gave back less VRAM\n",
                         (long long) left);
    }
    /// Frees the physical memory and the addresses.
    void release() {
        range_.release();
        chunks_ = 0;
        gran_ = 0;
    }
    uint8_t* base() const { return range_.base(); }
    bool reserved() const { return chunks_ > 0; }
    bool mapped() const { return chunks_ > 0 && range_.mapped_count() == chunks_; }
    /// The bytes the last `ensure` asked for, in whole chunks (0 when nothing is reserved).
    uint64_t bytes() const { return (uint64_t) chunks_ * gran_; }

private:
    VmmRange range_;
    int64_t chunks_ = 0;    ///< the chunks `map` maps and `bytes()` reports (a former, larger reservation stays)
    uint64_t gran_ = 0;     ///< the chunk size those chunks were counted in
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
