#include "update_store.h"
#include "profile_scope.h"
#include "linux_aligned_file_reader.h"
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <fstream>
#include <list>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <tsl/robin_map.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef USE_AIO
#include <cerrno>
#include <libaio.h>
#endif

namespace hvs_update {
#ifdef HVS_PROFILE_PHASES
  void RepairStep::add(const RepairStep &other) {
    cpu_ns += other.cpu_ns;
    wall_ns += other.wall_ns;
    lock_ns += other.lock_ns;
    for (unsigned f = 0; f < file_count; ++f) {
      read_ns[f] += other.read_ns[f];
      rounds[f] += other.rounds[f];
      requests[f] += other.requests[f];
    }
  }
#endif
  void IOStats::add_insert_worker(const IOStats &worker) {
#define ADD_STAT(name) name += worker.name
#define ADD_FILE_STAT(name) name[f] += worker.name[f]
    for (unsigned f = 0; f < file_count; ++f) {
      ADD_FILE_STAT(read_pages);
      ADD_FILE_STAT(write_pages);
      ADD_FILE_STAT(overlay_reads);
      ADD_FILE_STAT(private_hits);
      ADD_FILE_STAT(duplicate_prefetch);
      ADD_FILE_STAT(backlink_read_pages);
      ADD_FILE_STAT(backlink_overlay_reads);
#ifdef HVS_PROFILE_PHASES
      ADD_FILE_STAT(media_rounds);
      ADD_FILE_STAT(media_requests);
      ADD_FILE_STAT(read_io_ns);
      ADD_FILE_STAT(write_io_ns);
#endif
    }
    ADD_STAT(distance_pairs);
    ADD_STAT(interval_ns);
    ADD_STAT(candidate_inputs);
    ADD_STAT(candidate_search_nodes);
    ADD_STAT(candidate_search_coordinate_reads);
    ADD_STAT(candidate_search_coordinate_overlay);
    ADD_STAT(backlink_prune_calls);
    ADD_STAT(page_lock_wait_ns);
    ADD_STAT(read_batches);
    ADD_STAT(write_batches);
    max_read_batch = std::max(max_read_batch, worker.max_read_batch);
    ADD_STAT(optimistic_retries);
    ADD_STAT(degree_reservation_retries);
    ADD_STAT(shared_cache_hits);
    ADD_STAT(shared_cache_misses);
    ADD_STAT(update_cache_hits);
    ADD_STAT(update_cache_misses);
    ADD_STAT(coordinate_requests);
    ADD_STAT(pq_hole_inserts);
    ADD_STAT(pq_append_inserts);
#ifdef HVS_PROFILE_PHASES
    for (unsigned i = 0; i < 7; ++i)
      phase_ns[i] += worker.phase_ns[i];
    ADD_STAT(insert_total_ns);
    ADD_STAT(reprune_ns);
    ADD_STAT(pq_table_ns);
    ADD_STAT(pq_lookup_ns);
    ADD_STAT(pareto_ns);
    ADD_STAT(pq_resident_copy_ns);
    ADD_STAT(append_lock_ns);
    ADD_STAT(entry_lock_ns);
    ADD_STAT(overlay_lock_ns);
    ADD_STAT(reverse_lock_ns);
    ADD_STAT(coordinate_calls);
    ADD_STAT(coordinate_cache_hits);
    ADD_STAT(coordinate_materialized_bytes);
#endif
#undef ADD_STAT
#undef ADD_FILE_STAT
  }
  void IOStats::add_repair_worker(const IOStats &worker) {
    add_insert_worker(worker);
    repair_source_pairs += worker.repair_source_pairs;
    repair_candidate_pairs += worker.repair_candidate_pairs;
    repair_shortlist_pairs += worker.repair_shortlist_pairs;
    repair_pq_pages += worker.repair_pq_pages;
    repair_pq_codes += worker.repair_pq_codes;
    prefilter_rows += worker.prefilter_rows;
    prefilter_pairs += worker.prefilter_pairs;
    prefilter_removed += worker.prefilter_removed;
    prefilter_protected += worker.prefilter_protected;
    for (unsigned i = 0; i < 3; ++i)
      repair_rows[i] += worker.repair_rows[i];
#ifdef HVS_PROFILE_PHASES
    consolidate_prune_ns += worker.consolidate_prune_ns;
    prefilter_ns += worker.prefilter_ns;
    for (unsigned i = 0; i < 3; ++i) {
      repair_ns[i] += worker.repair_ns[i];
      repair_prefilter_ns[i] += worker.repair_prefilter_ns[i];
      repair_tier_nodes[i] += worker.repair_tier_nodes[i];
      for (unsigned phase = 0; phase < 4; ++phase)
        repair_steps[i][phase].add(worker.repair_steps[i][phase]);
      for (unsigned kind = 0; kind < 3; ++kind)
        repair_tier_distances[i][kind] += worker.repair_tier_distances[i][kind];
      for (unsigned kind = 0; kind < 2; ++kind)
        repair_tier_ranges[i][kind] += worker.repair_tier_ranges[i][kind];
    }
    repair_cpu_ns += worker.repair_cpu_ns;
#endif
  }

  namespace {
    uint64_t now_ns() {
      return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count();
    }
    void require(bool value, const char *message) {
      if (!value)
        throw std::runtime_error(message);
    }
  }  // namespace

  Page::Page(bool zero) {
    void *p = nullptr;
    if (posix_memalign(&p, page_bytes, page_bytes))
      throw std::bad_alloc();
    data_ = static_cast<unsigned char *>(p);
    if (zero)
      std::memset(data_, 0, page_bytes);
  }
  Page::~Page() {
    std::free(data_);
  }

  struct PrivatePageCache::Impl {
    struct Entry {
      uint64_t key, version;
      std::unique_ptr<Page> page;
    };
    size_t limit;
    std::list<Entry> lru;
    tsl::robin_map<uint64_t, std::list<Entry>::iterator> index;
    explicit Impl(size_t bytes) : limit(bytes / page_bytes) {
      index.reserve(limit);
    }
  };
  PrivatePageCache::PrivatePageCache(size_t bytes)
      : impl_(std::make_unique<Impl>(bytes)) {
    require(impl_->limit, "update cache must hold at least one page");
  }
  PrivatePageCache::~PrivatePageCache() = default;
  bool PrivatePageCache::read(uint64_t key, uint64_t version, void *dst,
                              size_t length) {
    auto found = impl_->index.find(key);
    if (found == impl_->index.end() || found->second->version != version)
      return false;
    auto entry = found->second;
    impl_->lru.splice(impl_->lru.begin(), impl_->lru, entry);
    std::memcpy(dst, entry->page->data(), length);
    return true;
  }
  void PrivatePageCache::remember(uint64_t key, uint64_t version,
                                  const void *src, size_t length) {
    auto &cache = *impl_;
    const auto found = cache.index.find(key);
    const bool present = found != cache.index.end();
    if (present) {
      cache.lru.splice(cache.lru.begin(), cache.lru, found->second);
    } else if (cache.lru.size() == cache.limit) {
      const auto lru = std::prev(cache.lru.end());
      cache.index.erase(lru->key);
      cache.lru.splice(cache.lru.begin(), cache.lru, lru);
    } else {
      cache.lru.push_front({ key, version, std::make_unique<Page>(false) });
    }
    auto &entry = cache.lru.front();
    entry.key = key;
    entry.version = version;
    std::memcpy(entry.page->data(), src, length);
    if (!present)
      cache.index.emplace(key, cache.lru.begin());
  }

  struct PageStore::Impl {
    struct ReadCache {
      using Entry = std::pair<uint64_t, std::unique_ptr<Page>>;
      unsigned file;
      uint64_t limit;
      size_t bytes;
      std::vector<std::unique_ptr<Page>> resident;
      std::mutex mutex;
      std::list<Entry> lru;
      std::unordered_map<uint64_t, std::list<Entry>::iterator> entries;

      ReadCache(unsigned selected_file, uint64_t pages, size_t page_length)
          : file(selected_file), limit(pages), bytes(page_length) {
      }
      bool read(uint64_t page, Page &result) {
        if (!resident.empty()) {
          if (page >= resident.size())
            return false;
          std::memcpy(result.data(), resident[page]->data(), bytes);
          return true;
        }
        std::lock_guard<std::mutex> held(mutex);
        auto found = entries.find(page);
        if (found == entries.end())
          return false;
        lru.splice(lru.begin(), lru, found->second);
        std::memcpy(result.data(), found->second->second->data(), bytes);
        return true;
      }
      void remember(uint64_t page, const void *data) {
        if (!resident.empty())
          return;
        std::lock_guard<std::mutex> held(mutex);
        auto found = entries.find(page);
        if (found != entries.end()) {
          lru.splice(lru.begin(), lru, found->second);
          return;
        }
        std::unique_ptr<Page> buffer;
        if (lru.size() == limit) {
          entries.erase(lru.back().first);
          buffer = std::move(lru.back().second);
          lru.pop_back();
        } else {
          buffer = std::make_unique<Page>(false);
        }
        std::memcpy(buffer->data(), data, bytes);
        lru.emplace_front(page, std::move(buffer));
        entries.emplace(page, lru.begin());
      }
    };
    LinuxAlignedFileReader reader;
    int fd[file_count] = {-1, -1, -1};
    std::array<uint64_t, file_count> capacity;
    std::array<unsigned, file_count> lengths;
    std::atomic<uint64_t> initialized_pages[file_count];
    std::unique_ptr<std::shared_mutex[]> locks[file_count];
    std::unique_ptr<std::atomic<uint64_t>[]> versions[file_count];
    std::unique_ptr<unsigned char[]> image[file_count];
    bool dram;
    bool batching = false;  // Set by the exclusive batch owner.
    std::array<uint64_t, file_count> batch_initial_pages{};
    std::map<uint64_t, std::unique_ptr<Page>> staged[file_count];
    std::mutex staged_mutex;
    std::unique_ptr<ReadCache> read_cache;

    Impl(const std::array<std::string, file_count> &paths, const std::array<uint64_t, file_count> &bounds,
         bool use_dram, unsigned pq_bytes)
        : capacity(bounds), lengths{page_bytes, page_bytes, pq_bytes}, dram(use_dram) {
      require(pq_bytes == page_bytes || pq_bytes == 4096, "unsupported PQ page length");
      for (unsigned f = 0; f < file_count; ++f) {
        struct stat st;
        require(capacity[f] && ::stat(paths[f].c_str(), &st) == 0 && S_ISREG(st.st_mode),
                "page store requires existing regular files");
        require(st.st_size >= 0 && uint64_t(st.st_size) % lengths[f] == 0 &&
                    uint64_t(st.st_size) <= capacity[f] * lengths[f],
                "unaligned or oversized page file");
        initialized_pages[f].store(uint64_t(st.st_size) / lengths[f]);
        locks[f] = std::make_unique<std::shared_mutex[]>(capacity[f]);
        versions[f] = std::make_unique<std::atomic<uint64_t>[]>(capacity[f]);
        for (uint64_t page = 0; page < capacity[f]; ++page)
          versions[f][page].store(0, std::memory_order_relaxed);
        if (dram) {
          image[f].reset(new unsigned char[capacity[f] * lengths[f]]);
          std::ifstream in(paths[f], std::ios::binary);
          require(bool(in.read(reinterpret_cast<char *>(image[f].get()), st.st_size)), "read DRAM page image");
        }
      }
      if (!dram) {
        reader.strategy = 0;
        reader.open(paths[0], true, false, false);
        fd[0] = reader.file_desc;
        for (unsigned f = 1; f < file_count; ++f) {
          fd[f] = ::open(paths[f].c_str(), O_RDWR | O_DIRECT | O_LARGEFILE);
          if (fd[f] < 0) {
            while (--f)
              ::close(fd[f]);
            reader.close();
            throw std::runtime_error("open direct page file");
          }
        }
      }
    }
    ~Impl() {
      if (!dram) {
        for (unsigned f = 1; f < file_count; ++f)
          ::close(fd[f]);
        reader.close();
      }
    }
    unsigned checked(File file, uint64_t page) {
      unsigned f = static_cast<unsigned>(file);
      require(f < file_count && page < capacity[f], "physical page outside max-points");
      return f;
    }
    bool load_request(unsigned f, uint64_t page, Page &buffer, std::vector<IORequest> &requests, IOStats &stats) {
      require(page < initialized_pages[f].load(std::memory_order_acquire), "page read beyond initialized file");
      if (batching) {
#ifdef HVS_PROFILE_PHASES
        ProfileScope wait(stats.detail_profile ? &stats.overlay_lock_ns : nullptr);
#endif
        std::lock_guard<std::mutex> lock(staged_mutex);
#ifdef HVS_PROFILE_PHASES
        wait.stop();
#endif
        auto found = staged[f].find(page);
        if (found != staged[f].end()) {
          std::memcpy(buffer.data(), found->second->data(), lengths[f]);
          ++stats.overlay_reads[f];
          return false;
        }
        // Workers may append pages in a different order. A gap beyond the
        // pre-batch file size still has its initial zero contents.
        if (page >= batch_initial_pages[f]) {
          std::memset(buffer.data(), 0, lengths[f]);
          return false;
        }
      }
      if (read_cache && read_cache->file == f) {
#ifdef HVS_PROFILE_PHASES
        ProfileScope copy(stats.detail_profile && !read_cache->resident.empty() ? &stats.pq_resident_copy_ns : nullptr);
#endif
        if (read_cache->read(page, buffer)) {
          ++stats.shared_cache_hits;
          return false;
        }
        ++stats.shared_cache_misses;
      }
      if (dram)
        std::memcpy(buffer.data(), image[f].get() + page * lengths[f], lengths[f]);
      else
        requests.emplace_back(page * lengths[f], lengths[f], reinterpret_cast<char *>(buffer.data()), 0, 0);
      return true;
    }
    void read_requests(unsigned f, std::vector<IORequest> &requests, size_t pages, IOStats &stats) {
      if (!pages)
        return;
#ifdef HVS_PROFILE_PHASES
      const auto tick = profile_now();
      ++stats.media_rounds[f];
      stats.media_requests[f] += dram ? pages : requests.size();
#endif
      if (!dram) {
        if (f == static_cast<unsigned>(File::coordinates))
          stats.coordinate_requests += requests.size();
        reader.read_fd(fd[f], requests, reader.get_ctx());
      }
#ifdef HVS_PROFILE_PHASES
      stats.read_io_ns[f] += profile_now() - tick;
#endif
      stats.read_pages[f] += pages;
      if (read_cache && read_cache->file == f)
        for (const auto &request : requests)
          read_cache->remember(request.offset / lengths[f], request.buf);
      ++stats.read_batches;
      stats.max_read_batch = std::max<uint64_t>(stats.max_read_batch, pages);
    }
    void read_locked(unsigned f, uint64_t page, Page &buffer, IOStats &stats) {
      if (cached(f, page, buffer, stats))
        return;
      static thread_local std::vector<IORequest> requests;
      requests.clear();
      const bool from_media = load_request(f, page, buffer, requests, stats);
      read_requests(f, requests, from_media, stats);
      remember(f, page, buffer, stats);
    }
    bool cached(unsigned f, uint64_t page, Page &buffer, IOStats &stats) {
      if (!stats.update_cache || f == static_cast<unsigned>(File::coordinates))
        return false;
      if (stats.update_cache->read(page * file_count + f,
                                   versions[f][page].load(), buffer.data(),
                                   lengths[f])) {
        ++stats.update_cache_hits;
        return true;
      }
      ++stats.update_cache_misses;
      return false;
    }
    void remember(unsigned f, uint64_t page, Page &buffer, IOStats &stats) {
      if (stats.update_cache && f != static_cast<unsigned>(File::coordinates))
        stats.update_cache->remember(page * file_count + f,
                                     versions[f][page].load(), buffer.data(),
                                     lengths[f]);
    }
    void write_locked(unsigned f, uint64_t page, Page &buffer, IOStats &stats) {
      if (batching) {
#ifdef HVS_PROFILE_PHASES
        ProfileScope wait(stats.detail_profile ? &stats.overlay_lock_ns : nullptr);
#endif
        std::lock_guard<std::mutex> lock(staged_mutex);
#ifdef HVS_PROFILE_PHASES
        wait.stop();
#endif
        auto &record = staged[f][page];
        if (!record)
          record = std::make_unique<Page>(false);
        std::memcpy(record->data(), buffer.data(), lengths[f]);
        return;
      }
#ifdef HVS_PROFILE_PHASES
      const auto tick = profile_now();
#endif
      if (dram)
        std::memcpy(image[f].get() + page * lengths[f], buffer.data(), lengths[f]);
      else {
        std::vector<IORequest> requests;
        requests.emplace_back(page * lengths[f], lengths[f], reinterpret_cast<char *>(buffer.data()), 0, 0);
        reader.write_fd(fd[f], requests, reader.get_ctx());
      }
#ifdef HVS_PROFILE_PHASES
      stats.write_io_ns[f] += profile_now() - tick;
#endif
      ++stats.write_pages[f];
      ++stats.write_batches;
    }
    void write_pages_locked(unsigned f, const std::vector<std::pair<uint64_t, Page *>> &writes, IOStats &stats) {
#ifdef USE_AIO
      if (!dram) {
        std::array<struct iocb, read_batch_pages> blocks{};
        std::array<struct iocb *, read_batch_pages> requests{};
        std::array<struct io_event, read_batch_pages> complete{};
        for (size_t i = 0; i < writes.size(); ++i) {
          const auto &write = writes[i];
          io_prep_pwrite(&blocks[i], fd[f], write.second->data(), lengths[f], write.first * lengths[f]);
          requests[i] = &blocks[i];
        }
        const auto begin = now_ns();
        auto ctx = reinterpret_cast<io_context_t>(reader.get_ctx());
        const int submitted = io_submit(ctx, writes.size(), requests.data());
        int received = 0;
        while (received < submitted) {
          const int count = io_getevents(ctx, 1, submitted - received, complete.data() + received, nullptr);
          if (count == -EINTR)
            continue;
          // Returning with requests still in flight would release their payloads.
          if (count <= 0)
            std::terminate();
          received += count;
        }
        require(submitted == static_cast<int>(writes.size()), "incomplete page write submission");
        for (int i = 0; i < received; ++i)
          require(complete[i].res == lengths[f] && complete[i].res2 == 0, "failed batched page write");
        stats.write_pages[f] += writes.size();
        ++stats.write_batches;
#ifdef HVS_PROFILE_PHASES
        stats.write_io_ns[f] += now_ns() - begin;
#endif
      } else
#endif
      {
        for (const auto &write : writes)
          write_locked(f, write.first, *write.second, stats);
      }
    }
  };

  PageStore::PageStore(const std::array<std::string, file_count> &paths,
                       const std::array<uint64_t, file_count> &capacity, bool dram, unsigned pq_bytes)
      : impl_(std::make_unique<Impl>(paths, capacity, dram, pq_bytes)) {
  }
  PageStore::~PageStore() = default;
  uint64_t PageStore::read(File file, uint64_t page, Page &p, IOStats &stats) {
    unsigned f = impl_->checked(file, page);
    uint64_t start = now_ns();
    std::shared_lock<std::shared_mutex> lock(impl_->locks[f][page]);
    stats.page_lock_wait_ns += now_ns() - start;
    impl_->read_locked(f, page, p, stats);
    return impl_->versions[f][page].load(std::memory_order_relaxed);
  }
  uint64_t PageStore::read_for_update(File file, uint64_t page, Page &buffer, IOStats &stats) {
    unsigned f = impl_->checked(file, page);
    auto tick = now_ns();
    std::shared_lock<std::shared_mutex> held(impl_->locks[f][page]);
    stats.page_lock_wait_ns += now_ns() - tick;
    if (page < impl_->initialized_pages[f].load(std::memory_order_acquire)) {
      impl_->read_locked(f, page, buffer, stats);
    } else
      std::memset(buffer.data(), 0, impl_->lengths[f]);
    return impl_->versions[f][page].load();
  }
  uint64_t PageStore::version(File file, uint64_t page) const {
    unsigned f = impl_->checked(file, page);
    return impl_->versions[f][page].load(std::memory_order_acquire);
  }
  void PageStore::modify(File file, uint64_t page, const std::function<void(unsigned char *)> &change, IOStats &stats) {
    unsigned f = impl_->checked(file, page);
    uint64_t start = now_ns();
    std::unique_lock<std::shared_mutex> lock(impl_->locks[f][page]);
    stats.page_lock_wait_ns += now_ns() - start;
    static thread_local Page private_page(false);
    if (page < impl_->initialized_pages[f].load(std::memory_order_acquire)) {
      impl_->read_locked(f, page, private_page, stats);
    } else
      std::memset(private_page.data(), 0, impl_->lengths[f]);
    // New append pages start completely zeroed, including their unused slots.
    // No read is issued beyond EOF. pwrite extends in exact page units.
    change(private_page.data());
    impl_->write_locked(f, page, private_page, stats);
    auto size = impl_->initialized_pages[f].load();
    while (size < page + 1 && !impl_->initialized_pages[f].compare_exchange_weak(size, page + 1)) {
    }
    impl_->versions[f][page].fetch_add(1, std::memory_order_release);
  }
  void PageStore::read_many(File file, const std::vector<uint64_t> &pages, const std::vector<Page *> &buffers,
                            IOStats &stats, std::vector<uint64_t> &versions) {
    require(pages.size() == buffers.size(), "batch size mismatch");
    unsigned f = static_cast<unsigned>(file);
    require(f < file_count, "invalid batch file");
    for (size_t i = 0; i < pages.size(); ++i) {
      impl_->checked(file, pages[i]);
      require(!i || pages[i - 1] < pages[i], "batch pages must be sorted and unique");
    }
    versions.resize(pages.size());
    // Bound locks as well as I/O requests. Each page remains locked through its
    // completed read into the private buffer; no cross-page snapshot is promised.
    // 48 leaves headroom beneath GCC11 TSan's 64-held-lock detector limit.
    for (size_t first = 0; first < pages.size(); first += read_batch_pages) {
      size_t n = std::min<size_t>(read_batch_pages, pages.size() - first);
      std::array<std::shared_lock<std::shared_mutex>, read_batch_pages> held;
      static thread_local std::vector<IORequest> requests;
      requests.clear();
      size_t from_media = 0;
      std::array<bool, read_batch_pages> missed{};
      for (size_t j = 0; j < n; ++j) {
        auto page = pages[first + j];
        auto tick = now_ns();
        held[j] = std::shared_lock<std::shared_mutex>(impl_->locks[f][page]);
        stats.page_lock_wait_ns += now_ns() - tick;
        require(page < impl_->initialized_pages[f].load(std::memory_order_acquire), "batch beyond EOF");
        versions[first + j] = impl_->versions[f][page].load();
        missed[j] = !impl_->cached(f, page, *buffers[first + j], stats);
        if (missed[j])
          from_media += impl_->load_request(f, page, *buffers[first + j],
                                            requests, stats);
      }
      impl_->read_requests(f, requests, from_media, stats);
      for (size_t j = 0; j < n; ++j)
        if (missed[j])
          impl_->remember(f, pages[first + j], *buffers[first + j], stats);
    }
  }
  bool PageStore::compare_write(File file, uint64_t page, uint64_t expected, Page &buffer,
                                const std::function<bool()> &reserve, const std::function<void()> &commit,
                                IOStats &stats) {
    unsigned f = impl_->checked(file, page);
    auto tick = now_ns();
    std::unique_lock<std::shared_mutex> held(impl_->locks[f][page]);
    stats.page_lock_wait_ns += now_ns() - tick;
    if (impl_->versions[f][page].load() != expected)
      return false;
    if (!reserve()) {
      ++stats.degree_reservation_retries;
      return false;
    }
    impl_->write_locked(f, page, buffer, stats);
    auto size = impl_->initialized_pages[f].load();
    while (size < page + 1 && !impl_->initialized_pages[f].compare_exchange_weak(size, page + 1)) {
    }
    commit();
    impl_->versions[f][page].fetch_add(1, std::memory_order_release);
    return true;
  }
  bool PageStore::compare_write_topology_batch(const std::vector<TopologyWrite> &writes, IOStats &stats) {
    const auto f = static_cast<unsigned>(File::topology);
    require(!impl_->batching && !writes.empty() && writes.size() <= read_batch_pages, "invalid topology write batch");
    std::array<std::unique_lock<std::shared_mutex>, read_batch_pages> locks;
    const auto tick = now_ns();
    for (size_t i = 0; i < writes.size(); ++i) {
      const auto page = writes[i].page;
      require(page < impl_->initialized_pages[f].load() && (!i || writes[i - 1].page < page),
              "topology batch pages must exist and be sorted");
      locks[i] = std::unique_lock<std::shared_mutex>(impl_->locks[f][page]);
      if (impl_->versions[f][page].load() != writes[i].version)
        return false;
    }
    stats.page_lock_wait_ns += now_ns() - tick;
    for (const auto &write : writes)
      if (!write.reserve()) {
        ++stats.degree_reservation_retries;
        return false;
      }

    std::vector<std::pair<uint64_t, Page *>> pages;
    pages.reserve(writes.size());
    for (const auto &write : writes)
      pages.emplace_back(write.page, write.payload);
    impl_->write_pages_locked(f, pages, stats);
    for (const auto &write : writes) {
      write.commit();
      impl_->versions[f][write.page].fetch_add(1, std::memory_order_release);
    }
    ++stats.repair_write_rounds;
    stats.repair_write_max = std::max<uint64_t>(stats.repair_write_max, writes.size());
    return true;
  }
  void PageStore::read_quiescent_coordinates(const std::vector<uint64_t> &pages,
                                             unsigned char *buffer,
                                             IOStats &stats) {
    const auto file = static_cast<unsigned>(File::coordinates);
    require(!impl_->batching && !impl_->read_cache,
            "coalesced coordinate read needs a quiescent page store");
    const auto extent = impl_->initialized_pages[file].load();
    for (size_t i = 0; i < pages.size(); ++i)
      require(pages[i] < extent && (!i || pages[i - 1] < pages[i]),
              "invalid coalesced coordinate page sequence");
    constexpr size_t max_run_pages = (2 * 1024 * 1024) / page_bytes;
    std::vector<IORequest> requests;
    requests.reserve(read_batch_pages);
    size_t submitted = 0;
    for (size_t i = 0; i < pages.size();) {
      size_t end = i + 1;
      while (end < pages.size() && end - i < max_run_pages &&
             pages[end] == pages[end - 1] + 1)
        ++end;
      const auto bytes = (end - i) * page_bytes;
      auto *dst = buffer + i * page_bytes;
      const auto offset = pages[i] * page_bytes;
      if (impl_->dram) {
        std::memcpy(dst, impl_->image[file].get() + offset, bytes);
      } else {
        requests.emplace_back(offset, bytes, reinterpret_cast<char *>(dst), 0,
                              0);
      }
      submitted += end - i;
      if (requests.size() == read_batch_pages || end == pages.size()) {
        impl_->read_requests(file, requests, submitted, stats);
        requests.clear();
        submitted = 0;
      }
      i = end;
    }
  }
  void PageStore::sync() {
    if (!impl_->dram)
      for (unsigned f = 0; f < file_count; ++f)
        require(::fsync(impl_->fd[f]) == 0, "fsync snapshot");
  }
  void PageStore::begin_batch() {
    require(!impl_->batching, "page batch already active");
    for (unsigned f = 0; f < file_count; ++f)
      impl_->batch_initial_pages[f] = impl_->initialized_pages[f].load(std::memory_order_relaxed);
    impl_->batching = true;
  }
  uint64_t PageStore::begin_read_cache(File file, unsigned percent, IOStats &preload) {
    const auto f = static_cast<unsigned>(file);
    require(!impl_->dram && !impl_->batching && !impl_->read_cache && (file == File::pq || file == File::coordinates) &&
                percent > 0 && percent <= 100,
            "shared cache requires a quiescent SSD index and valid capacity");
    const auto pages = impl_->initialized_pages[f].load(std::memory_order_relaxed);
    const auto limit = std::max<uint64_t>(1, pages * percent / 100);
    auto cache = std::make_unique<Impl::ReadCache>(f, limit, impl_->lengths[f]);
    if (percent == 100) {
      cache->resident.reserve(pages);
      std::vector<uint64_t> ids, versions;
      std::vector<Page *> buffers;
      for (uint64_t first = 0; first < pages; first += read_batch_pages) {
        ids.clear();
        buffers.clear();
        for (auto page = first; page < std::min<uint64_t>(pages, first + read_batch_pages); ++page) {
          ids.push_back(page);
          cache->resident.push_back(std::make_unique<Page>(false));
          buffers.push_back(cache->resident.back().get());
        }
        read_many(file, ids, buffers, preload, versions);
      }
    }
    impl_->read_cache = std::move(cache);
    return limit * impl_->lengths[f];
  }
  void PageStore::end_read_cache() {
    require(!impl_->batching, "cannot release a shared cache during a write batch");
    impl_->read_cache.reset();
  }
  const unsigned char *PageStore::resident_pq_page(uint64_t page) const {
    const auto &cache = impl_->read_cache;
    if (!cache || cache->file != static_cast<unsigned>(File::pq) || page >= cache->resident.size())
      return nullptr;
    return cache->resident[page]->data();
  }
  void PageStore::flush_batch(IOStats &stats, bool concurrent) {
    require(impl_->batching, "no active page batch");
    // The overlay only grows until this barrier. Every aligned Page buffer
    // reserves 8 KiB, even when only 4 KiB is used by a PQ record page.
    for (const auto &file : impl_->staged)
      stats.overlay_peak_bytes += file.size() * page_bytes;
    stats.overlay_peak_pq_bytes = impl_->staged[static_cast<unsigned>(File::pq)].size() * page_bytes;
    impl_->batching = false;
    // Publish appended PQ and coordinates before the corresponding topology.
    for (auto file : {File::coordinates, File::pq, File::topology}) {
      const unsigned f = static_cast<unsigned>(file);
      if (concurrent && !impl_->dram) {
        std::vector<std::pair<uint64_t, Page *>> writes;
        std::vector<std::unique_lock<std::shared_mutex>> locks;
        writes.reserve(read_batch_pages);
        locks.reserve(read_batch_pages);
        for (const auto &item : impl_->staged[f]) {
          locks.emplace_back(impl_->locks[f][item.first]);
          writes.emplace_back(item.first, item.second.get());
          if (writes.size() == read_batch_pages) {
            impl_->write_pages_locked(f, writes, stats);
            writes.clear();
            locks.clear();
          }
        }
        if (!writes.empty())
          impl_->write_pages_locked(f, writes, stats);
      } else {
        for (const auto &item : impl_->staged[f]) {
          std::unique_lock<std::shared_mutex> lock(impl_->locks[f][item.first]);
          impl_->write_locked(f, item.first, *item.second, stats);
        }
      }
      impl_->staged[f].clear();
    }
  }
  void PageStore::export_image(File file, const std::string &path) {
    const unsigned f = static_cast<unsigned>(file);
    require(impl_->dram && !impl_->batching && f < file_count, "export needs a quiescent DRAM image");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(impl_->image[f].get()),
              impl_->initialized_pages[f].load() * impl_->lengths[f]);
    require(bool(out), "write DRAM page image");
  }

  AtomicBitmap::AtomicBitmap(uint32_t capacity) : capacity_(capacity) {
    require(capacity > 0, "zero bitmap capacity");
    bits_ = std::make_unique<std::atomic<uint64_t>[]>(words());
    for (uint64_t i = 0; i < words(); ++i)
      bits_[i].store(0, std::memory_order_relaxed);
  }
  bool AtomicBitmap::test(uint32_t id) const {
    require(id < capacity_, "bitmap ID outside max-points");
    return (bits_[id / 64].load(std::memory_order_acquire) >> (id % 64)) & 1;
  }
  void AtomicBitmap::set(uint32_t id) {
    require(id < capacity_, "bitmap ID outside max-points");
    bits_[id / 64].fetch_or(uint64_t(1) << (id % 64), std::memory_order_release);
  }
  std::unique_ptr<uint64_t[]> AtomicBitmap::snapshot() const {
    auto out = std::make_unique<uint64_t[]>(words());
    for (uint64_t i = 0; i < words(); ++i)
      out[i] = bits_[i].load(std::memory_order_acquire);
    return out;
  }
}  // namespace hvs_update
