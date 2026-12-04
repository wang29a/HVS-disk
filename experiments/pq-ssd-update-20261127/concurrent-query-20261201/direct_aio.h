#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace hvs_update::concurrent {

  constexpr size_t kAioBatchLimit = 64;

  struct DirectIORequest {
    uint64_t offset;
    size_t length;
    void *buffer;
  };

  struct PhysicalWrite {
    uint64_t page;
    const unsigned char *source;
  };

  // RAII per-thread libaio context registration/deregistration.
  // Nested guards on the same thread share a single context and destroy it
  // when the outermost guard exits.
  class AioContextGuard {
   public:
    explicit AioContextGuard(unsigned max_events = 256);
    ~AioContextGuard();
    AioContextGuard(const AioContextGuard &) = delete;
    AioContextGuard &operator=(const AioContextGuard &) = delete;
  };

  // Returns true if the current thread has an active registered AIO context.
  bool aio_context_registered() noexcept;

  // Robust direct AIO batch read/write:
  // - retries io_getevents on -EINTR
  // - verifies every completion has res == request.length and res2 == 0
  // - never returns while kernel requests remain in flight
  void aio_read_batch(int fd, const std::vector<DirectIORequest> &requests);
  void aio_write_batch(int fd, const std::vector<DirectIORequest> &requests);

  // Physical slot backing storage for both DRAM and O_DIRECT files.
  // Supports dynamic physical slot growth without invalidating concurrent readers.
  class SlotBackingFile {
   public:
    SlotBackingFile(const std::string &path, size_t page_bytes, bool dram, bool read_only = false);
    ~SlotBackingFile();
    SlotBackingFile(const SlotBackingFile &) = delete;
    SlotBackingFile &operator=(const SlotBackingFile &) = delete;

    size_t page_bytes() const noexcept {
      return page_bytes_;
    }
    uint64_t initial_pages() const noexcept {
      return initial_pages_;
    }
    bool dram() const noexcept {
      return dram_;
    }
    uint64_t allocated_bytes() const noexcept {
      return allocated_bytes_.load(std::memory_order_acquire);
    }

    void read_pages(const std::vector<std::pair<uint64_t, unsigned char *>> &requests) const;
    void write_pages(const std::vector<PhysicalWrite> &requests);
    void preallocate(uint64_t target_pages);
    void sync();

   private:
    static constexpr size_t kPagesPerChunk = 4096;
    static constexpr size_t kMaxChunks = 4096;  // Up to 16M pages per file.

    unsigned char *ensure_chunk(size_t chunk_index);
    const unsigned char *chunk_ptr(size_t chunk_index) const;
    void ensure_file_bytes(uint64_t required_bytes);

    size_t page_bytes_;
    uint64_t initial_pages_ = 0;
    bool dram_;
    bool read_only_;
    int fd_ = -1;
    std::atomic<uint64_t> allocated_bytes_{0};
    std::array<std::atomic<unsigned char *>, kMaxChunks> chunks_{};
    mutable std::mutex grow_mutex_;
  };

}  // namespace hvs_update::concurrent
