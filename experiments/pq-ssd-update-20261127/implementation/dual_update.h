#pragma once
#include "deg_prune.h"
#include "edge_layout.h"
#include "distance.h"
#include "pq_table.h"
#include "update_store.h"
#include "in_degree_guard.h"
#include "in_degree_ledger.h"
#ifdef HVS_CONCURRENT_QUERY
#include "../concurrent-query-20261201/thread_pool.h"
#endif
#include <atomic>
#include <deque>
#include <iosfwd>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <tsl/robin_map.h>

namespace hvs_update {
  struct InsertionDiagnosis {
    bool exact_candidates = false, protect_indegree = true;
    bool previous_reverse = false;
    std::vector<std::vector<uint32_t>> original_candidates;
    bool replay_original_candidates = false;
    std::ostream *new_edge_trace = nullptr;
    std::function<std::vector<Edge>(uint32_t, const std::vector<uint32_t> &)> original_reverse_prune;
  };
  struct Options {
    uint32_t max_points = 0;
    unsigned L_ins = 200, C_ins = 100, degree = 40, update_threads = 4;
    bool exact_reprune = true;
#ifdef __AVX512F__
    bool repair_simd_exact = true;
#else
    bool repair_simd_exact = false;
#endif
    bool dram = true, edge_distances = false;
    bool concurrent_query = false;
    bool reclaim_slots = false;
#ifdef HVS_CONCURRENT_QUERY
    std::vector<int> update_cpus;
#endif
    bool read_only_coordinates = false;
    bool report_delete_indegree = false;
    bool detail_profile = false;
    bool pq_sparse = false;
    bool scan_live_center = false;
    bool expanded_only_prefilter = false;
    bool repair_usage = false, repair_pq = false;
    bool repair_plan_only = false, repair_distance_stats = false;
    bool repair_stage_profile = false;
    bool repair_batch_writes = false, repair_entry_reuse = false;
    bool repair_batch_reads = false, repair_expand_adc = false;
    bool repair_parallel_plan = false, repair_expand_deleted_only = false;
    bool insert_simd_exact = false, insert_batch_writes = false;
    bool uniform_update_simd = false;
    unsigned acar_angle = 0, pq_cache_percent = 0, construction_depth = 200;
    bool repair_expand_all_tiers = false, repair_skip_incoming = false;
    unsigned delete_prefilter = 0, repair_expand_limit = 0;
    unsigned repair_block_mib = 0, repair_mixed = 0;
    unsigned update_cache_mib = 0, deferred_backlinks = 0;
    unsigned refresh_max_threads = 0;
    unsigned refresh_chunk_groups = 0;
    double refresh_rate_rows_per_s = 0.0;
    bool repack_prealloc_pq = false;
    double repack_write_mib_per_s = 0.0;
    unsigned pq_page_bytes = page_bytes;
    unsigned coord_page_bytes = page_bytes;
    std::string pq_hot_ids, pq_order, initial_tags, center_state, initial_deleted;
    std::string repair_coordinate_trace;
    std::string stale_state;
    double consolidate_ratio = .05;
    std::string base_graph = "B";
    const InsertionDiagnosis *insertion_diagnosis = nullptr;
  };
  struct QueryResult {
    uint32_t id;
    uint64_t tag;
    float distance;
  };
  struct QueryWork {
    IOStats io;
    uint64_t expanded = 0, pq_evaluations = 0, exact_evaluations = 0;
    std::vector<uint64_t> *tuning_pq_frequency = nullptr;
#ifdef HVS_CONCURRENT_QUERY
    concurrent::LockWaitStats locks;
    uint64_t generation = 0;
    uint64_t staged_page_hits[file_count] = {};
#endif
  };
#ifdef HVS_CONCURRENT_QUERY
  struct ConcurrentHooks {
    std::function<void(uint64_t generation)> on_query_pinned;
    std::function<void(uint64_t generation, uint64_t logical_page)> on_query_after_topo_page;
    std::function<void(uint32_t id)> before_point_commit;
    std::function<void(uint32_t id)> after_point_commit;
    std::function<void(uint64_t generation)> before_draft_publish;
    // Optional wave boundary inside insert_batch (e.g. count/2 for exact 0.5% GT snapshot).
    size_t insert_wave_split = 0;
    std::function<void(size_t committed_in_batch)> on_insert_wave_done;
    // Optional token-bucket rate limiter (in update-point units). Returning false requests early
    // cooperative stop (used by timed delete-phase probes before publish_delete_draft).
    std::function<bool(double tokens)> acquire_update_tokens;
    // Optional callback after each repaired surviving node in consolidate (argument = point-equivalent).
    std::function<void(double point_equiv)> on_repair_node_done;
    // When true, parallel_repair consumes 1.00 * deleted_points tokens (used in timed delete-probe
    // where publish_delete_draft is skipped), instead of reserving 0.03 * deleted_points for scan/write.
    bool exact_repair_pacing = false;
  };
#endif

  class DualUpdate {
   public:
    DualUpdate(const std::string &directory, Options options);
    ~DualUpdate();
    uint32_t insert(const float *x, const float *y, uint64_t tag, IOStats &stats);
    void insert_batch(const float *x, const float *y, size_t count,
                      uint64_t first_tag, IOStats &stats, unsigned threads = 1,
                      const std::vector<size_t> &order = {},
                      const std::vector<size_t> &lane_bounds = {},
                      unsigned refresh_min_stale = 0);
    bool erase(uint64_t tag);
    void consolidate(IOStats &stats, unsigned threads = 1);
    void refresh_intervals(IOStats &stats, unsigned threads, unsigned min_stale);
    bool consolidation_due() const;
    std::vector<QueryResult> search(const float *x, const float *y, float alpha, unsigned k, unsigned L,
                                    unsigned rerank, QueryWork &stats);
    std::vector<uint32_t> neighbors(uint32_t id, IOStats &stats);
    // Offline gate inspection only; normal search/update never retains this
    // complete adjacency. Read each physical page once into a private buffer.
    std::vector<std::vector<uint32_t> >
    audit_topology(IOStats &stats, uint64_t *stale_edges = nullptr);
    void audit_incoming(const std::vector<std::vector<uint32_t>> &graph) const;
    void repack_dram_pq();
#ifdef HVS_CONCURRENT_QUERY
    void set_concurrent_hooks(const ConcurrentHooks *hooks) {
      concurrent_hooks_ = hooks;
    }
    void repack_pq(IOStats &stats, size_t extra_tail_slots = 0);
    concurrent::PageSlots::Counts slot_counts(File file) const;
    uint64_t current_generation() const;
    size_t published_page_count(File file) const;
    size_t reclaimed_free_count() const;
    uint64_t reclaimed_pending_count() const;
    uint64_t reclaimed_reused_total() const;
    uint64_t reclaimed_total() const;
    std::array<uint64_t, file_count> backing_file_bytes() const;
    uint32_t live_points() const;
#endif
    std::vector<float> copy_coordinates_for_audit(uint32_t id, IOStats &stats);
    std::vector<uint32_t> entries() const;
    std::vector<uint32_t> indegree_snapshot() const;
    std::vector<uint8_t> positive_indegree_history() const;
    DegreeCounters degree_counters() const;
    uint32_t allocated() const {
      return next_id_.load(std::memory_order_acquire);
    }
    uint32_t initial_points() const {
      return initial_;
    }
    uint32_t capacity() const {
      return options_.max_points;
    }
    uint32_t dim1() const {
      return d1_;
    }
    uint32_t dim2() const {
      return d2_;
    }
    bool committed(uint32_t id) const {
      return committed_.test(id);
    }
    bool deleted(uint32_t id) const {
      return deleted_.test(id);
    }
    uint64_t tag(uint32_t id) const {
      return tags_[id].load(std::memory_order_acquire);
    }
    bool consolidated(uint32_t id) const;
    void snapshot(const std::string &path);
    void export_image(File file, const std::string &path);
    void export_pq_positions(const std::string &path);
    void export_tags(const std::string &path);
    void export_deleted(const std::string &path);
    void export_center(const std::string &path);
    void export_stale(const std::string &path);
    size_t pq_cache_bytes() const;
    uint64_t begin_read_cache(File file, unsigned percent, IOStats &preload);
    void end_read_cache();
    uint64_t probe_candidates(const float *x, const float *y, IOStats &stats);

   private:
     struct RepairCoordinates;
    struct Context;
    struct Entry {
      uint32_t id;
      float x, y;
    };
    std::unique_ptr<pipeann::Distance<float>> query_distance_;
    Options options_;
    std::string directory_;
    uint32_t initial_, d1_, d2_, record_bytes_, topo_per_page_, coord_per_page_;
    unsigned pq_per_page_ = 64;
    std::unique_ptr<PageStore> store_;
    AtomicBitmap committed_, deleted_, accounted_;
    std::unique_ptr<std::atomic<bool>[]> consolidated_;
    std::unique_ptr<uint32_t[]> topology_loc_, coordinate_loc_;
    std::unique_ptr<std::atomic<uint64_t>[]> tags_;
    std::vector<uint32_t> hot_ids_;
    std::vector<uint32_t> pq_positions_;
    std::unique_ptr<std::atomic<uint64_t>[]> pq_occupied_;
    uint32_t pq_reserved_pages_ = 0;
    std::atomic<uint32_t> next_pq_append_{0};
    std::vector<uint8_t> hot_codes_;
    std::vector<std::unique_ptr<PrivatePageCache> > update_caches_;
    std::unique_ptr<std::atomic<uint64_t> []> stale_masks_;
    pipeann::FixedChunkPQTable<float> pq1_, pq2_;
    unsigned chunks1_ = 0, chunks2_ = 0;
    std::vector<float> center1_, center2_;
    std::vector<double> center_sum_;
    uint32_t center_count_ = 0;
    std::vector<Entry> entry_frontier_;
    bool has_active_repair_frontier_ = false;
    std::atomic<uint32_t> next_id_, marked_count_{0}, merged_count_{0};
    mutable std::shared_mutex entry_mutex_;
    std::shared_mutex merge_mutex_;
    std::shared_mutex batch_mutex_;
#ifdef HVS_CONCURRENT_QUERY
    struct ReclaimPool {
      mutable std::mutex mutex;
      std::deque<uint32_t> free_ids;
      std::atomic<uint64_t> pending_count{0};
      std::atomic<uint64_t> total_reclaimed{0};
      std::atomic<uint64_t> total_reused{0};
    };
    std::shared_mutex update_mutex_;
    std::shared_ptr<const std::vector<uint32_t>> published_pq_positions_;
    std::unique_ptr<concurrent::FixedThreadPool> update_pool_;
    std::shared_ptr<ReclaimPool> reclaim_pool_;
    const ConcurrentHooks *concurrent_hooks_ = nullptr;
#endif
    bool failed_batch_ = false;
    mutable std::mutex tag_mutex_, deletion_mutex_;
    tsl::robin_map<uint64_t, uint32_t> tag_to_id_;
    // Counts physical edges from committed source records. Soft deletion leaves
    // routing edges in place; consolidation accounts for actual row changes.
    AtomicDegreeLedger ledger_;
    // Telemetry only: never held across pruning, page I/O, or count reservation.
    mutable std::mutex degree_stats_mutex_;
    struct ReverseChange {
      uint32_t source, target;
      bool add;
    };
    std::vector<std::vector<uint32_t>> incoming_;
    std::mutex incoming_mutex_;
    void update_incoming(const std::vector<ReverseChange> &changes, IOStats &stats);
    uint64_t incoming_bytes() const;
    struct Pending {
      DualUpdate *owner;
      AtomicDegreeLedger::Transaction &transaction;
      DegreeCounters &counters;
      std::vector<ReverseChange> reverse;
      std::vector<std::pair<uint32_t, uint64_t>> refresh;
    };
    static thread_local Pending *pending_;
    uint32_t degree_count(uint32_t id);
    DegreeCounters &transaction_counters();
    DegreeCounters degree_stats_;
    struct DegreeUndo {
      uint32_t id, count;
      uint8_t positive;
    };
    using DegreeChanges = std::vector<DegreeUndo>;

    static Options resolve(const std::string &directory, Options options);
    uint32_t insert_one(const float *x, const float *y, uint64_t tag, IOStats &stats);
    std::vector<Edge> decode(const unsigned char *row) const;
    void decode_into(const unsigned char *row, std::vector<Edge> &result) const;
    std::vector<Edge> edges(uint32_t id, Context &context);
    std::vector<uint32_t> neighbors(uint32_t id, Context &context, float alpha = -1.f);
    const std::vector<float> &coordinates(uint32_t id, Context &context);
    const std::vector<pipeann::NeighborH> &insert_candidates(const float *x, const float *y, Context &context,
                                                             size_t output_count);
    const uint8_t *hot_code(uint32_t id) const;
    uint32_t pq_position(uint32_t id) const;
    uint32_t place_pq(uint32_t id, const std::vector<Edge> &outgoing);
    const uint8_t *pq_code(uint32_t id, Context &context);
    void prefetch_pq(const std::vector<uint32_t> &ids, Context &context);
    DistancePair pq_pair(uint32_t a, uint32_t b, Context &context);
    DistancePair exact_pair(uint32_t a, uint32_t b, Context &context);
    float center_distance(const float *x, const float *center, unsigned dimensions, bool active = false) const;
    std::vector<Edge> select(uint32_t source, std::vector<uint32_t> &candidates, bool exact, Context &context,
                             const std::vector<Edge> &stored = {}, std::ostream *trace = nullptr,
                             bool reverse_order = false, bool force_active = false,
                             const PairDistance *repair_distance = nullptr, PruneCounts *prune_counts = nullptr);
    void update_entries(uint32_t id, const float *x, const float *y, bool publish,
                        const std::vector<uint32_t> *outgoing, IOStats &stats);
    void rebuild_entries(Context &context);
    void rebuild_entries(IOStats &stats);
    void set_center(const std::function<bool(uint32_t)> &dead, IOStats &stats);
    void finish_insert_center(IOStats &stats);
    void rescore_live_entries(IOStats &stats);
    void refresh_backlinks(IOStats &stats, unsigned threads, unsigned min_stale,
                           bool force_active, bool chunked_batch = false);
    void refresh_repair_entries(const std::map<uint64_t, std::vector<uint32_t>> &affected,
                                const std::function<bool(uint32_t)> &dead, IOStats &stats,
                                const std::vector<Entry> *repaired = nullptr);
    void put_neighbors(unsigned char *page, uint32_t id, const std::vector<Edge> &neighbors);
    void modify_topology(uint64_t page, const std::function<void(unsigned char *, DegreeChanges &)> &change,
                         IOStats &stats, bool protect_indegree = true);
    using DeletePlans = std::map<uint64_t, std::vector<std::pair<uint32_t, std::vector<Edge>>>>;
    void write_delete_plans(const DeletePlans &plans, IOStats &stats);
    void degree_delta(uint32_t id, int delta, DegreeChanges &undo);
    void replace_neighbors(unsigned char *page, uint32_t id, const std::vector<Edge> &neighbors, DegreeChanges &undo);
#ifdef HVS_CONCURRENT_QUERY
    std::shared_ptr<const concurrent::Navigation>
    make_navigation(const std::vector<Entry> &frontier, const std::vector<float> &cx, const std::vector<float> &cy,
                    std::shared_ptr<const std::vector<uint32_t>> pq_pos) const;
    void decode_row_concurrent(const unsigned char *row, std::vector<Edge> &result) const;
    std::vector<QueryResult> search_concurrent(const float *x, const float *y, float alpha, unsigned k, unsigned L,
                                               unsigned rerank, QueryWork &work);
    void ensure_update_pool(unsigned threads);
    void publish_delete_draft(const DeletePlans &plans, const std::map<uint64_t, std::vector<uint32_t>> &live_affected,
                              const std::function<bool(uint32_t)> &dead, std::vector<double> &removed,
                              uint32_t &removed_count, bool reuse_entry, const std::vector<Entry> &repaired_scores,
                              const std::function<void()> &read_center_delta, uint32_t n, uint32_t frozen_count,
                              IOStats &stats, double write_tokens = 0.0);
#endif
  };
}  // namespace hvs_update
