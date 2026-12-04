#include "direct_aio.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

#if defined(__linux__) && defined(USE_AIO)
#include <libaio.h>
#endif

namespace hvs_update::concurrent {
  namespace {

    void require(bool ok, const char *message) {
      if (!ok)
        throw std::runtime_error(message);
    }

#if defined(__linux__) && defined(USE_AIO)
    struct ThreadAioState {
      io_context_t ctx = nullptr;
      unsigned refcount = 0;
      unsigned max_events = 0;
    };

    ThreadAioState &tls_aio() noexcept {
      static thread_local ThreadAioState state;
      return state;
    }

    void execute_aio_batch(int fd, const std::vector<DirectIORequest> &requests, bool write) {
      if (requests.empty())
        return;
      auto &state = tls_aio();
      // Auto-guard if caller did not explicitly register on a pool thread.
      bool ephemeral = false;
      if (state.refcount == 0) {
        io_context_t ctx = nullptr;
        const int rc = io_setup(256, &ctx);
        if (rc != 0)
          throw std::system_error(-rc, std::generic_category(), "io_setup");
        state.ctx = ctx;
        state.refcount = 1;
        state.max_events = 256;
        ephemeral = true;
      }
      struct EphemeralCleanup {
        bool active;
        ~EphemeralCleanup() {
          if (active) {
            auto &s = tls_aio();
            io_destroy(s.ctx);
            s.ctx = nullptr;
            s.refcount = 0;
            s.max_events = 0;
          }
        }
      } cleanup{ephemeral};

      std::array<struct iocb, kAioBatchLimit> blocks{};
      std::array<struct iocb *, kAioBatchLimit> ptrs{};
      std::array<struct io_event, kAioBatchLimit> events{};

      for (size_t base = 0; base < requests.size(); base += kAioBatchLimit) {
        const size_t n = std::min(kAioBatchLimit, requests.size() - base);
        for (size_t i = 0; i < n; ++i) {
          const auto &req = requests[base + i];
          if (write)
            io_prep_pwrite(&blocks[i], fd, req.buffer, req.length, static_cast<long long>(req.offset));
          else
            io_prep_pread(&blocks[i], fd, req.buffer, req.length, static_cast<long long>(req.offset));
          // Carry expected length in data pointer for O(1) completion verification.
          blocks[i].data = reinterpret_cast<void *>(req.length);
          ptrs[i] = &blocks[i];
        }

        int submitted = 0;
        for (;;) {
          submitted = io_submit(state.ctx, static_cast<long>(n), ptrs.data());
          if (submitted == -EINTR)
            continue;
          break;
        }
        if (submitted < 0)
          throw std::system_error(-submitted, std::generic_category(), write ? "io_submit pwrite" : "io_submit pread");

        int received = 0;
        while (received < submitted) {
          const int count = io_getevents(state.ctx, 1, submitted - received, events.data() + received, nullptr);
          if (count == -EINTR)
            continue;
          // Never return while submitted I/O still holds caller buffer pointers.
          if (count <= 0)
            std::terminate();
          received += count;
        }

        if (submitted != static_cast<int>(n))
          throw std::runtime_error(write ? "incomplete AIO write submission" : "incomplete AIO read submission");

        for (int i = 0; i < received; ++i) {
          const auto expected = reinterpret_cast<size_t>(events[i].data);
          if (events[i].res2 != 0 || events[i].res != expected) {
            const long signed_res = static_cast<long>(events[i].res);
            throw std::runtime_error(
                std::string(write ? "AIO write completion error: res=" : "AIO read completion error: res=") +
                std::to_string(signed_res) + ", expected=" + std::to_string(expected) +
                ", res2=" + std::to_string(static_cast<long>(events[i].res2)));
          }
        }
      }
    }
#else
    struct ThreadAioState {
      unsigned refcount = 0;
    };

    ThreadAioState &tls_aio() noexcept {
      static thread_local ThreadAioState state;
      return state;
    }

    void execute_posix_batch(int fd, const std::vector<DirectIORequest> &requests, bool write) {
      for (const auto &req : requests) {
        size_t done = 0;
        while (done < req.length) {
          const ssize_t rc = write
                                 ? ::pwrite(fd, static_cast<const unsigned char *>(req.buffer) + done,
                                            req.length - done, static_cast<off_t>(req.offset + done))
                                 : ::pread(fd, static_cast<unsigned char *>(req.buffer) + done, req.length - done,
                                           static_cast<off_t>(req.offset + done));
          if (rc < 0) {
            if (errno == EINTR)
              continue;
            throw std::system_error(errno, std::generic_category(), write ? "pwrite" : "pread");
          }
          if (rc == 0)
            throw std::runtime_error(write ? "short pwrite (0 bytes)" : "unexpected EOF in pread");
          done += static_cast<size_t>(rc);
        }
      }
    }
#endif

  }  // namespace

  AioContextGuard::AioContextGuard(unsigned max_events) {
    auto &state = tls_aio();
#if defined(__linux__) && defined(USE_AIO)
    if (state.refcount == 0) {
      io_context_t ctx = nullptr;
      const int rc = io_setup(static_cast<int>(max_events), &ctx);
      if (rc != 0)
        throw std::system_error(-rc, std::generic_category(), "AioContextGuard io_setup");
      state.ctx = ctx;
      state.max_events = max_events;
    }
#else
    (void) max_events;
#endif
    ++state.refcount;
  }

  AioContextGuard::~AioContextGuard() {
    auto &state = tls_aio();
    if (state.refcount == 0)
      return;
    --state.refcount;
#if defined(__linux__) && defined(USE_AIO)
    if (state.refcount == 0 && state.ctx != nullptr) {
      io_destroy(state.ctx);
      state.ctx = nullptr;
      state.max_events = 0;
    }
#endif
  }

  bool aio_context_registered() noexcept {
    return tls_aio().refcount > 0;
  }

  void aio_read_batch(int fd, const std::vector<DirectIORequest> &requests) {
#if defined(__linux__) && defined(USE_AIO)
    execute_aio_batch(fd, requests, false);
#else
    execute_posix_batch(fd, requests, false);
#endif
  }

  void aio_write_batch(int fd, const std::vector<DirectIORequest> &requests) {
#if defined(__linux__) && defined(USE_AIO)
    execute_aio_batch(fd, requests, true);
#else
    execute_posix_batch(fd, requests, true);
#endif
  }

  SlotBackingFile::SlotBackingFile(const std::string &path, size_t page_bytes, bool dram, bool read_only)
      : page_bytes_(page_bytes), dram_(dram), read_only_(read_only) {
    require(page_bytes_ == 4096 || page_bytes_ == 8192, "SlotBackingFile supports 4 KiB or 8 KiB pages");
    for (auto &chunk : chunks_)
      chunk.store(nullptr, std::memory_order_relaxed);
    struct stat st{};
    require(::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode), "SlotBackingFile requires existing regular file");
    require(st.st_size >= 0 && static_cast<uint64_t>(st.st_size) % page_bytes_ == 0,
            "SlotBackingFile file size is not page-aligned");
    initial_pages_ = static_cast<uint64_t>(st.st_size) / page_bytes_;
    if (dram_) {
      std::ifstream in(path, std::ios::binary);
      require(bool(in), "SlotBackingFile cannot open DRAM source file");
      uint64_t remaining = initial_pages_;
      size_t chunk_index = 0;
      while (remaining > 0) {
        const size_t pages_now = static_cast<size_t>(std::min<uint64_t>(remaining, kPagesPerChunk));
        unsigned char *chunk = ensure_chunk(chunk_index);
        require(bool(in.read(reinterpret_cast<char *>(chunk), static_cast<std::streamsize>(pages_now * page_bytes_))),
                "SlotBackingFile truncated DRAM read");
        remaining -= pages_now;
        ++chunk_index;
      }
    } else {
      int flags = read_only_ ? O_RDONLY : O_RDWR;
#ifdef O_DIRECT
      flags |= O_DIRECT;
#endif
#ifdef O_LARGEFILE
      flags |= O_LARGEFILE;
#endif
      fd_ = ::open(path.c_str(), flags);
      if (fd_ < 0)
        throw std::system_error(errno, std::generic_category(), "SlotBackingFile open " + path);
      allocated_bytes_.store(static_cast<uint64_t>(st.st_size), std::memory_order_release);
    }
  }

  SlotBackingFile::~SlotBackingFile() {
    if (fd_ >= 0)
      ::close(fd_);
    for (auto &chunk : chunks_) {
      unsigned char *ptr = chunk.load(std::memory_order_relaxed);
      if (ptr != nullptr)
        std::free(ptr);
    }
  }

  unsigned char *SlotBackingFile::ensure_chunk(size_t chunk_index) {
    require(chunk_index < kMaxChunks, "SlotBackingFile physical slot extent exceeds chunk table");
    if (unsigned char *existing = chunks_[chunk_index].load(std::memory_order_acquire))
      return existing;
    std::lock_guard<std::mutex> lock(grow_mutex_);
    if (unsigned char *existing = chunks_[chunk_index].load(std::memory_order_relaxed))
      return existing;
    void *ptr = nullptr;
    const size_t bytes = kPagesPerChunk * page_bytes_;
    if (::posix_memalign(&ptr, page_bytes_, bytes) != 0)
      throw std::bad_alloc();
    std::memset(ptr, 0, bytes);
    auto *bytes_ptr = static_cast<unsigned char *>(ptr);
    chunks_[chunk_index].store(bytes_ptr, std::memory_order_release);
    return bytes_ptr;
  }

  const unsigned char *SlotBackingFile::chunk_ptr(size_t chunk_index) const {
    require(chunk_index < kMaxChunks, "SlotBackingFile physical slot out of bounds");
    const unsigned char *ptr = chunks_[chunk_index].load(std::memory_order_acquire);
    require(ptr != nullptr, "SlotBackingFile read from unallocated DRAM chunk");
    return ptr;
  }

  void SlotBackingFile::read_pages(const std::vector<std::pair<uint64_t, unsigned char *>> &requests) const {
    if (requests.empty())
      return;
    if (dram_) {
      for (const auto &req : requests) {
        const size_t chunk = static_cast<size_t>(req.first / kPagesPerChunk);
        const size_t offset = static_cast<size_t>(req.first % kPagesPerChunk);
        std::memcpy(req.second, chunk_ptr(chunk) + offset * page_bytes_, page_bytes_);
      }
      return;
    }
    std::vector<DirectIORequest> io;
    io.reserve(requests.size());
    for (const auto &req : requests)
      io.push_back({req.first * page_bytes_, page_bytes_, req.second});
    aio_read_batch(fd_, io);
  }

  void SlotBackingFile::ensure_file_bytes(uint64_t required_bytes) {
    if (required_bytes <= allocated_bytes_.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> lock(grow_mutex_);
    const uint64_t cur = allocated_bytes_.load(std::memory_order_relaxed);
    if (required_bytes <= cur)
      return;
    // Pre-allocate in 64 MiB chunks so O_DIRECT pwrite never triggers per-page past-EOF XFS serialization.
    constexpr uint64_t kGrowStep = 64ULL << 20;
    const uint64_t target = ((required_bytes + kGrowStep - 1) / kGrowStep) * kGrowStep;
#if defined(__linux__)
    const int rc = ::posix_fallocate(fd_, static_cast<off_t>(cur), static_cast<off_t>(target - cur));
    if (rc != 0) {
      if (rc == EOPNOTSUPP || rc == EINVAL) {
        if (::ftruncate(fd_, static_cast<off_t>(target)) != 0)
          throw std::system_error(errno, std::generic_category(), "SlotBackingFile ftruncate");
      } else {
        throw std::system_error(rc, std::generic_category(), "SlotBackingFile posix_fallocate");
      }
    }
#else
    if (::ftruncate(fd_, static_cast<off_t>(target)) != 0)
      throw std::system_error(errno, std::generic_category(), "SlotBackingFile ftruncate");
#endif
    // Materialize newly extended extents sequentially in 1 MiB O_DIRECT writes so XFS marks
    // them written once (~40 ms per 64 MiB) instead of per-chunk unwritten-extent conversion (~10 s).
    constexpr size_t kZeroChunk = 1ULL << 20;
    void *raw_zero = nullptr;
    if (::posix_memalign(&raw_zero, page_bytes_, kZeroChunk) != 0)
      throw std::bad_alloc();
    std::unique_ptr<unsigned char, decltype(&std::free)> zero_buf(static_cast<unsigned char *>(raw_zero), &std::free);
    std::memset(zero_buf.get(), 0, kZeroChunk);
    for (uint64_t off = cur; off < target; off += kZeroChunk) {
      const size_t len = static_cast<size_t>(std::min<uint64_t>(kZeroChunk, target - off));
      size_t done = 0;
      while (done < len) {
        const ssize_t w = ::pwrite(fd_, zero_buf.get() + done, len - done, static_cast<off_t>(off + done));
        if (w < 0) {
          if (errno == EINTR)
            continue;
          throw std::system_error(errno, std::generic_category(), "SlotBackingFile materialize pwrite");
        }
        if (w == 0)
          throw std::runtime_error("SlotBackingFile short materialize pwrite");
        done += static_cast<size_t>(w);
      }
    }
    allocated_bytes_.store(target, std::memory_order_release);
  }

  void SlotBackingFile::write_pages(const std::vector<PhysicalWrite> &requests) {
    if (requests.empty())
      return;
    require(!read_only_, "SlotBackingFile cannot write read-only file");
    if (dram_) {
      for (const auto &req : requests) {
        const size_t chunk = static_cast<size_t>(req.page / kPagesPerChunk);
        const size_t offset = static_cast<size_t>(req.page % kPagesPerChunk);
        unsigned char *dst = ensure_chunk(chunk) + offset * page_bytes_;
        std::memcpy(dst, req.source, page_bytes_);
      }
      return;
    }
    uint64_t max_end = 0;
    std::vector<DirectIORequest> io;
    io.reserve(requests.size());
    for (const auto &req : requests) {
      const uint64_t off = req.page * page_bytes_;
      max_end = std::max(max_end, off + page_bytes_);
      io.push_back({off, page_bytes_, const_cast<unsigned char *>(req.source)});
    }
    ensure_file_bytes(max_end);
    aio_write_batch(fd_, io);
  }

  void SlotBackingFile::preallocate(uint64_t target_pages) {
    if (dram_ || read_only_ || target_pages == 0)
      return;
    ensure_file_bytes(target_pages * page_bytes_);
  }

  void SlotBackingFile::sync() {
    if (!dram_ && fd_ >= 0)
      require(::fsync(fd_) == 0, "SlotBackingFile fsync failed");
  }

}  // namespace hvs_update::concurrent
