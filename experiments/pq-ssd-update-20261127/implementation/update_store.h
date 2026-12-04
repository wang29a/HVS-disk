#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>
#ifdef HVS_CONCURRENT_QUERY
#include "../concurrent-query-20261201/concurrent_telemetry.h"
#include "../concurrent-query-20261201/direct_aio.h"
#include "../concurrent-query-20261201/page_reads.h"
#include "../concurrent-query-20261201/page_versions.h"
#endif

namespace hvs_update {
  constexpr uint64_t page_bytes = 8192;
  constexpr size_t read_batch_pages = 48;
  constexpr unsigned file_count = 3;
  enum class File : unsigned { topology = 0, coordinates = 1, pq = 2 };
  class PrivatePageCache;

#ifdef HVS_PROFILE_PHASES
  struct RepairStep {
    uint64_t cpu_ns = 0, wall_ns = 0, lock_ns = 0;
    uint64_t read_ns[file_count] = {}, rounds[file_count] = {}, requests[file_count] = {};
    void add(const RepairStep &other);
  };
#endif

  struct IOStats {
    uint64_t read_pages[file_count] = {}, write_pages[file_count] = {};
    uint64_t overlay_reads[file_count] = {}, private_hits[file_count] = {}, duplicate_prefetch[file_count] = {};
    uint64_t distance_pairs = 0, interval_ns = 0;
    uint64_t candidate_inputs = 0, candidate_search_nodes = 0, candidate_search_coordinate_reads = 0;
    uint64_t candidate_search_coordinate_overlay = 0;
    uint64_t backlink_prune_calls = 0, backlink_read_pages[file_count] = {}, backlink_overlay_reads[file_count] = {};
    uint64_t cache_bytes = 0, reverse_graph_bytes = 0;
    uint64_t repair_rows[3] = {};
    uint64_t shared_cache_hits = 0, shared_cache_misses = 0;
    uint64_t update_cache_hits = 0, update_cache_misses = 0;
    PrivatePageCache *update_cache = nullptr;
    uint64_t prefilter_rows = 0, prefilter_pairs = 0, prefilter_removed = 0,
             prefilter_protected = 0;
    uint64_t pq_hole_inserts = 0, pq_append_inserts = 0;
    uint64_t overlay_peak_bytes = 0, overlay_peak_pq_bytes = 0;
    uint64_t backlink_refresh_ns = 0, backlink_refresh_rows = 0,
             backlink_refresh_prefilter_rows = 0;
    uint64_t backlink_refresh_coordinates = 0;
    uint64_t coordinate_requests = 0;
    uint64_t repair_nodes = 0, repair_unique_vectors = 0,
             repair_candidate_uses = 0;
    uint64_t repair_blocks = 0, repair_block_peak_bytes = 0,
             repair_block_read_ns = 0, repair_block_plan_ns = 0;
    uint64_t repair_pq_load_ns = 0;
    uint64_t repair_coordinate_pages = 0;
    uint64_t repair_source_pairs = 0, repair_candidate_pairs = 0,
             repair_shortlist_pairs = 0;
    uint64_t repair_pq_pages = 0, repair_pq_codes = 0,
             repair_multi_affected = 0, repair_deleted_edges = 0;
    uint64_t entry_score_vectors = 0, entry_score_pages = 0, entry_score_reused = 0;
    uint64_t repair_write_rounds = 0, repair_write_max = 0;
    uint64_t repair_scan_ns = 0;
    bool detail_profile = false;
    uint64_t page_lock_wait_ns = 0;
#ifdef HVS_PROFILE_PHASES
    uint64_t media_rounds[file_count] = {}, media_requests[file_count] = {};
    RepairStep repair_steps[3][4], repair_serial[3];
    uint64_t repair_tier_nodes[3] = {}, repair_tier_distances[3][3] = {}, repair_tier_ranges[3][2] = {};
    uint64_t phase_ns[7] = {}, insert_total_ns = 0, reprune_ns = 0;
    uint64_t consolidate_plan_ns = 0, consolidate_prune_ns = 0, consolidate_write_ns = 0, consolidate_entry_ns = 0;
    uint64_t consolidate_repair_wall_ns = 0;
    uint64_t repair_ns[3] = {}, repair_prefilter_ns[3] = {};
    uint64_t entry_mean_ns = 0, entry_score_ns = 0, entry_frontier_ns = 0, entry_mean_pages = 0, entry_mean_io_ns = 0;
    uint64_t center_delta_ns = 0, center_delta_pages = 0, insert_center_ns = 0;
    uint64_t repair_read_io_ns[file_count] = {}, repair_lock_ns = 0, repair_cpu_ns = 0;
    uint64_t pq_table_ns = 0, pq_lookup_ns = 0, pareto_ns = 0, pq_resident_copy_ns = 0;
    uint64_t append_lock_ns = 0, entry_lock_ns = 0, overlay_lock_ns = 0, reverse_lock_ns = 0, prefilter_ns = 0;
    uint64_t insert_flush_ns = 0;
    uint64_t read_io_ns[file_count] = {}, write_io_ns[file_count] = {};
    uint64_t coordinate_calls = 0, coordinate_cache_hits = 0, coordinate_materialized_bytes = 0;
#endif
    uint64_t read_batches = 0, write_batches = 0, max_read_batch = 0;
    uint64_t optimistic_retries = 0, degree_reservation_retries = 0;
    unsigned insert_threads = 1;
    unsigned consolidate_threads = 1;
    void add_insert_worker(const IOStats &worker);
    void add_repair_worker(const IOStats &worker);
};

// One owner per update lane; the page store validates file versions under its
// existing page locks before copying bytes out of this LRU.
class PrivatePageCache {
 public:
  explicit PrivatePageCache(size_t bytes);
  ~PrivatePageCache();
  bool read(uint64_t key, uint64_t version, void *dst, size_t length);
  void remember(uint64_t key, uint64_t version, const void *src, size_t length);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  };

  // Each read returns an owned page, never a pointer into a shared cache.
  class Page {
   public:
    explicit Page(bool zero = true);
    ~Page();
    Page(const Page &) = delete;
    Page &operator=(const Page &) = delete;
    unsigned char *data() {
      return data_;
    }
    const unsigned char *data() const {
      return data_;
    }

   private:
    unsigned char *data_;
  };

  // One physical lock domain shared by every read and read-modify-write.
  // Bounds are fixed at load time and include future append pages.
  class PageStore {
   public:
    PageStore(const std::array<std::string, file_count> &paths, const std::array<uint64_t, file_count> &capacity,
              bool dram, unsigned pq_bytes = page_bytes, bool read_only_coordinates = false,
              bool concurrent_query = false, unsigned coord_bytes = page_bytes);
    ~PageStore();
    PageStore(const PageStore &) = delete;
    PageStore &operator=(const PageStore &) = delete;
    uint64_t read(File file, uint64_t page, Page &private_page, IOStats &stats);
    void read_many(File file, const std::vector<uint64_t> &pages, const std::vector<Page *> &buffers, IOStats &stats,
                   std::vector<uint64_t> &versions);
    // Caller owns the exclusive update barrier for the complete operation.
    void read_quiescent_coordinates(const std::vector<uint64_t> &pages,
                                    unsigned char *buffer, IOStats &stats);
    // False means the page version or an atomic indegree reservation changed.
    // Preparation is outside the write lock; commit runs after completed write.
    bool compare_write(File file, uint64_t page, uint64_t expected, Page &buffer, const std::function<bool()> &reserve,
                       const std::function<void()> &commit, IOStats &stats);
    struct TopologyWrite {
      uint64_t page, version;
      Page *payload;
      std::function<bool()> reserve;
      std::function<void()> commit;
    };
    bool compare_write_topology_batch(const std::vector<TopologyWrite> &writes, IOStats &stats);
    uint64_t read_for_update(File file, uint64_t page, Page &buffer, IOStats &stats);
    uint64_t version(File file, uint64_t page) const;
    void modify(File file, uint64_t page, const std::function<void(unsigned char *)> &change, IOStats &stats);
    void sync();
    void begin_batch();
    uint64_t begin_read_cache(File file, unsigned percent, IOStats &preload);
    void end_read_cache();
    const unsigned char *resident_pq_page(uint64_t page) const;
    void flush_batch(IOStats &stats, bool concurrent = false);
    void export_image(File file, const std::string &path);
    void reorder_dram_pq(const std::vector<uint32_t> &source_slots);
#ifdef HVS_CONCURRENT_QUERY
    bool concurrent_mode() const;
    void init_versions(std::shared_ptr<const concurrent::Navigation> navigation, uint32_t extent);
    std::shared_ptr<concurrent::PageVersions> versions() const;
    concurrent::PageSlots::Counts slot_counts(File file) const;
    concurrent::PageSlots::Ref acquire_physical_slot(File file, concurrent::PageSlots::Buffer staged = {});
    void read_physical_slots(File file, const std::vector<concurrent::PhysicalRead> &requests, IOStats &stats) const;
    void write_physical_slots(File file, const std::vector<concurrent::PhysicalWrite> &requests, IOStats &stats);
    void bump_logical_versions(File file, const std::vector<uint64_t> &logical_pages);
    void set_initialized_pages(File file, uint64_t page_count);
    uint64_t initialized_page_count(File file) const;
    unsigned page_length(File file) const;
    uint64_t backing_bytes(File file) const;
    void preallocate_backing(File file, uint64_t target_pages);
#endif

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };

  class AtomicBitmap {
   public:
    explicit AtomicBitmap(uint32_t capacity);
    bool test(uint32_t id) const;
    void set(uint32_t id);
    void clear(uint32_t id);
    std::unique_ptr<uint64_t[]> snapshot() const;
    uint32_t capacity() const {
      return capacity_;
    }
    uint64_t words() const {
      return (uint64_t(capacity_) + 63) / 64;
    }

   private:
    uint32_t capacity_;
    std::unique_ptr<std::atomic<uint64_t>[]> bits_;
  };
}  // namespace hvs_update
