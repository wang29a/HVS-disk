#ifdef HVS_CONCURRENT_QUERY

#include "../implementation/beam_search.h"
#include "../implementation/dual_update.h"
#include "../implementation/entry_frontier.h"
#include "../implementation/profile_scope.h"
#include "ssd_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace hvs_update {
  namespace {

    void require(bool value, const char *message) {
      if (!value)
        throw std::runtime_error(message);
    }

    uint64_t page_count_for(uint64_t n, uint64_t per_page) {
      require(per_page > 0, "record exceeds page size");
      return (n + per_page - 1) / per_page;
    }

    // Query-local page cache keyed by logical page and validated by exact Slot pointer.
    // Reuses aligned Page buffers and scratch containers per thread (mirroring DualUpdate::Context)
    // so queries do not allocate/free hundreds of 8 KiB aligned buffers on every search.
    struct ConcurrentQueryScratch {
      struct Entry {
        const concurrent::PageSlots::Slot *slot_ptr = nullptr;
        std::unique_ptr<Page> page;
      };
      struct Lane {
        tsl::robin_map<uint64_t, size_t> index;
        std::vector<Entry> entries;
        size_t used = 0;

        size_t acquire(const concurrent::PageSlots::Slot *slot_ptr) {
          if (used == entries.size())
            entries.push_back({slot_ptr, std::make_unique<Page>(false)});
          else
            entries[used].slot_ptr = slot_ptr;
          return used++;
        }
        void reset() {
          index.clear();
          used = 0;
        }
      };

      std::array<Lane, file_count> lanes;
      std::vector<uint64_t> ordered;
      std::vector<concurrent::PageSlots::Ref> slots;
      std::vector<concurrent::PageSlots::Ref> missing_slots;
      std::vector<unsigned char *> missing_dests;
      std::vector<uint64_t> missing_logical;
      std::vector<size_t> missing_buf_idx;
      std::vector<float> t1, t2, dist1, dist2;
      std::vector<uint8_t> packed1, packed2;
      std::vector<uint64_t> page_scratch;
      std::vector<Edge> row_scratch;
      bool active = false;

      void reset_pages() {
        for (auto &lane : lanes)
          lane.reset();
        slots.clear();
        missing_slots.clear();
      }
    };

    thread_local ConcurrentQueryScratch tls_query_scratch;

    class ViewPageCache {
     public:
      ViewPageCache(const concurrent::PageVersions::QueryView &view, const PageStore &store, QueryWork &work)
          : view_(view),
            store_(store),
            work_(work),
            nested_(tls_query_scratch.active ? std::make_unique<ConcurrentQueryScratch>() : nullptr),
            scratch_(nested_ ? *nested_ : tls_query_scratch) {
        scratch_.active = true;
      }

      ~ViewPageCache() {
        scratch_.reset_pages();
        scratch_.active = false;
      }

      ConcurrentQueryScratch &scratch() {
        return scratch_;
      }

      void prefetch(File file, const std::vector<uint64_t> &logical_pages) {
        if (logical_pages.empty())
          return;
        const unsigned f = static_cast<unsigned>(file);
        const auto pfile = static_cast<concurrent::PageFile>(f);
        auto &ordered = scratch_.ordered;
        ordered.assign(logical_pages.begin(), logical_pages.end());
        std::sort(ordered.begin(), ordered.end());
        ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
        work_.io.duplicate_prefetch[f] += logical_pages.size() - ordered.size();

        // Pin all requested slots in one view lookup; leases stay alive through I/O completion.
        auto &slots = scratch_.slots;
        view_.pages_into(pfile, ordered, slots);
        auto &lane = scratch_.lanes[f];
        auto &missing_slots = scratch_.missing_slots;
        auto &missing_dests = scratch_.missing_dests;
        auto &missing_logical = scratch_.missing_logical;
        auto &missing_buf_idx = scratch_.missing_buf_idx;
        missing_slots.clear();
        missing_dests.clear();
        missing_logical.clear();
        missing_buf_idx.clear();

        for (size_t i = 0; i < ordered.size(); ++i) {
          const uint64_t logical = ordered[i];
          const auto &slot = slots[i];
          auto it = lane.index.find(logical);
          if (it != lane.index.end() && lane.entries[it->second].slot_ptr == slot.get()) {
            ++work_.io.private_hits[f];
            continue;
          }
          const size_t buf_idx = lane.acquire(slot.get());
          missing_slots.push_back(slot);
          missing_dests.push_back(lane.entries[buf_idx].page->data());
          missing_logical.push_back(logical);
          missing_buf_idx.push_back(buf_idx);
        }

        if (missing_slots.empty()) {
          slots.clear();
          return;
        }

        const size_t bytes = store_.page_length(file);
        const auto counts = concurrent::read_pinned_slots(
            missing_slots, missing_dests, bytes,
            [&](const std::vector<concurrent::PhysicalRead> &requests) {
              store_.read_physical_slots(file, requests, work_.io);
            });
        work_.staged_page_hits[f] += counts.staged_pages;
        work_.io.overlay_reads[f] += counts.staged_pages;

        for (size_t i = 0; i < missing_logical.size(); ++i)
          lane.index[missing_logical[i]] = missing_buf_idx[i];
        missing_slots.clear();
        slots.clear();
      }

      const unsigned char *read(File file, uint64_t logical) {
        const unsigned f = static_cast<unsigned>(file);
        auto &lane = scratch_.lanes[f];
        const auto it = lane.index.find(logical);
        if (it != lane.index.end())
          return lane.entries[it->second].page->data();
        prefetch(file, {logical});
        const auto after = lane.index.find(logical);
        require(after != lane.index.end(), "ViewPageCache missing prefetched page");
        return lane.entries[after->second].page->data();
      }

     private:
      const concurrent::PageVersions::QueryView &view_;
      const PageStore &store_;
      QueryWork &work_;
      std::unique_ptr<ConcurrentQueryScratch> nested_;
      ConcurrentQueryScratch &scratch_;
    };

  }  // namespace

  std::shared_ptr<const concurrent::Navigation>
  DualUpdate::make_navigation(const std::vector<Entry> &frontier, const std::vector<float> &cx,
                              const std::vector<float> &cy,
                              std::shared_ptr<const std::vector<uint32_t>> pq_pos) const {
    auto nav = std::make_shared<concurrent::Navigation>();
    nav->entries.reserve(frontier.size());
    for (const auto &entry : frontier)
      nav->entries.push_back(entry.id);
    nav->center_x = cx;
    nav->center_y = cy;
    nav->pq_positions = std::move(pq_pos);
    return nav;
  }

  void DualUpdate::decode_row_concurrent(const unsigned char *row, std::vector<Edge> &result) const {
    uint32_t count = 0;
    std::memcpy(&count, row, 4);
    require(count <= options_.degree, "concurrent topology degree corrupt");
    result.resize(count);
    const unsigned stride = options_.edge_distances ? 16 : 8;
    for (auto &edge : result) {
      row += 4;
      std::memcpy(&edge.id, row, 4);
      std::memcpy(edge.ranges.data(), row + 4, 4);
      require(edge.id < options_.max_points && valid_ranges(edge.ranges),
              "concurrent invalid edge or alpha interval");
      if (options_.edge_distances) {
        std::memcpy(&edge.distance.first, row + 8, 4);
        std::memcpy(&edge.distance.second, row + 12, 4);
        require(std::isfinite(edge.distance.first) && edge.distance.first >= 0 &&
                    std::isfinite(edge.distance.second) && edge.distance.second >= 0,
                "concurrent invalid edge distance");
      }
      row += stride - 4;
    }
  }

  void DualUpdate::ensure_update_pool(unsigned threads) {
    if (!update_pool_ || update_pool_->size() < threads)
      update_pool_ = std::make_unique<concurrent::FixedThreadPool>(threads, options_.update_cpus);
  }

  concurrent::PageSlots::Counts DualUpdate::slot_counts(File file) const {
    return store_->slot_counts(file);
  }

  uint64_t DualUpdate::current_generation() const {
    require(options_.concurrent_query && store_->versions(), "current_generation requires concurrent_query");
    return store_->versions()->current_generation();
  }

  size_t DualUpdate::published_page_count(File file) const {
    require(options_.concurrent_query && store_->versions(), "published_page_count requires concurrent_query");
    return store_->versions()->current_page_count(static_cast<concurrent::PageFile>(file));
  }

  size_t DualUpdate::reclaimed_free_count() const {
    if (!reclaim_pool_)
      return 0;
    std::lock_guard<std::mutex> lock(reclaim_pool_->mutex);
    return reclaim_pool_->free_ids.size();
  }

  uint64_t DualUpdate::reclaimed_pending_count() const {
    return reclaim_pool_ ? reclaim_pool_->pending_count.load(std::memory_order_acquire) : 0;
  }

  uint64_t DualUpdate::reclaimed_reused_total() const {
    return reclaim_pool_ ? reclaim_pool_->total_reused.load(std::memory_order_acquire) : 0;
  }

  uint64_t DualUpdate::reclaimed_total() const {
    return reclaim_pool_ ? reclaim_pool_->total_reclaimed.load(std::memory_order_acquire) : 0;
  }

  std::array<uint64_t, file_count> DualUpdate::backing_file_bytes() const {
    return {store_->backing_bytes(File::topology), store_->backing_bytes(File::coordinates),
            store_->backing_bytes(File::pq)};
  }

  uint32_t DualUpdate::live_points() const {
    const uint32_t n = allocated();
    uint32_t live = 0;
    for (uint32_t id = 0; id < n; ++id)
      if (committed_.test(id) && !deleted_.test(id))
        ++live;
    return live;
  }

  std::vector<QueryResult> DualUpdate::search_concurrent(const float *x, const float *y, float alpha, unsigned k,
                                                         unsigned L, unsigned rerank, QueryWork &work) {
    require(!failed_batch_, "query after failed update batch");
    require(store_->versions() != nullptr, "concurrent search missing PageVersions");
    const uint64_t query_t0 = concurrent::steady_now_ns();
    concurrent::LockStatsScope lock_scope(&work.locks);

    auto view = store_->versions()->pin();
    work.generation = view.generation();
    const auto &nav = view.navigation();
    const auto &pq_pos = *nav.pq_positions;

    if (concurrent_hooks_ && concurrent_hooks_->on_query_pinned)
      concurrent_hooks_->on_query_pinned(view.generation());

    ViewPageCache cache(view, *store_, work);
    auto &sc = cache.scratch();

    // Prepare PQ lookup tables once per query (reusing thread-local scratch buffers).
    sc.t1.resize(chunks1_ * 256);
    sc.t2.resize(chunks2_ * 256);
    pq1_.populate_chunk_distances(x, sc.t1.data());
    pq2_.populate_chunk_distances(y, sc.t2.data());
    auto &t1 = sc.t1;
    auto &t2 = sc.t2;
    auto &packed1 = sc.packed1;
    auto &packed2 = sc.packed2;
    auto &dist1 = sc.dist1;
    auto &dist2 = sc.dist2;
    auto &page_scratch = sc.page_scratch;
    auto &row_scratch = sc.row_scratch;

    uint32_t cached_extent = view.visible_extent();
    auto ready = [&](unsigned id) -> bool {
      if (id >= cached_extent) {
        cached_extent = view.visible_extent();
        if (id >= cached_extent)
          return false;
      }
      return committed_.test(id);
    };

    auto pool = query_beam(
        nav.entries, L,
        [&](const std::vector<unsigned> &ids) {
          std::vector<float> fused;
          if (ids.empty())
            return fused;
          if (work.tuning_pq_frequency)
            for (auto id : ids)
              ++work.tuning_pq_frequency->at(id);
          page_scratch.clear();
          for (auto id : ids) {
            if (hot_code(id))
              continue;
            const uint32_t pos = pq_pos.at(id);
            page_scratch.push_back(pos / pq_per_page_);
          }
          cache.prefetch(File::pq, page_scratch);
          packed1.resize(ids.size() * chunks1_);
          packed2.resize(ids.size() * chunks2_);
          for (size_t j = 0; j < ids.size(); ++j) {
            const uint32_t id = ids[j];
            const uint8_t *code = hot_code(id);
            if (!code) {
              const uint32_t pos = pq_pos.at(id);
              code = cache.read(File::pq, pos / pq_per_page_) + (pos % pq_per_page_) * 128;
            }
            std::memcpy(packed1.data() + j * chunks1_, code, chunks1_);
            std::memcpy(packed2.data() + j * chunks2_, code + chunks1_, chunks2_);
          }
          dist1.resize(ids.size());
          dist2.resize(ids.size());
          pq_dist_lookup(packed1.data(), ids.size(), chunks1_, t1.data(), dist1.data());
          pq_dist_lookup(packed2.data(), ids.size(), chunks2_, t2.data(), dist2.data());
          fused.reserve(ids.size());
          for (size_t j = 0; j < ids.size(); ++j)
            fused.push_back(alpha * std::sqrt(std::max(0.f, dist1[j])) +
                            (1.f - alpha) * std::sqrt(std::max(0.f, dist2[j])));
          work.io.distance_pairs += ids.size();
          work.pq_evaluations += ids.size();
          return fused;
        },
        [&](const std::vector<unsigned> &ids) {
          page_scratch.clear();
          for (auto id : ids)
            page_scratch.push_back(topology_loc_[id] / topo_per_page_);
          cache.prefetch(File::topology, page_scratch);
        },
        [&](unsigned id) {
          const uint32_t loc = topology_loc_[id];
          const uint64_t logical_page = loc / topo_per_page_;
          const unsigned char *page = cache.read(File::topology, logical_page);
          decode_row_concurrent(page + (loc % topo_per_page_) * record_bytes_, row_scratch);
          if (concurrent_hooks_ && concurrent_hooks_->on_query_after_topo_page)
            concurrent_hooks_->on_query_after_topo_page(view.generation(), logical_page);
          std::vector<uint32_t> active;
          active.reserve(row_scratch.size());
          for (const auto &edge : row_scratch)
            if (active_at(edge.ranges, alpha))
              active.push_back(edge.id);
          return active;
        },
        ready, work.expanded);

    // Filter soft-deleted candidates before exact rerank.
    std::vector<uint32_t> ids;
    ids.reserve(rerank);
    for (const auto &v : pool)
      if (!deleted_.test(v.id) && ids.size() < rerank)
        ids.push_back(v.id);
    std::sort(ids.begin(), ids.end());

    // Rerank reads committed (including not-yet-flushed staged) coordinate pages via QueryView.
    page_scratch.clear();
    page_scratch.reserve(ids.size());
    for (auto id : ids)
      page_scratch.push_back(coordinate_loc_[id] / coord_per_page_);
    cache.prefetch(File::coordinates, page_scratch);

    std::vector<QueryResult> result;
    result.reserve(ids.size());
    for (auto id : ids) {
      const uint32_t loc = coordinate_loc_[id];
      const float *xy = reinterpret_cast<const float *>(cache.read(File::coordinates, loc / coord_per_page_) +
                                                        (loc % coord_per_page_) * (d1_ + d2_) * 4);
      const float a = query_distance_->compare(x, xy, d1_);
      const float b = query_distance_->compare(y, xy + d1_, d2_);
      result.push_back(
          {id, tags_[id].load(std::memory_order_acquire),
           alpha * std::sqrt(std::max(0.f, a)) + (1.f - alpha) * std::sqrt(std::max(0.f, b))});
      ++work.exact_evaluations;
    }
    std::sort(result.begin(), result.end(), [](const QueryResult &a, const QueryResult &b) {
      return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    });

    // Final linearizable deletion filter with telemetry.
    {
      const uint64_t dt0 = concurrent::steady_now_ns();
      std::lock_guard<std::mutex> guard(deletion_mutex_);
      work.locks.deletion_wait_ns += concurrent::steady_now_ns() - dt0;
      ++work.locks.deletion_calls;
      result.erase(std::remove_if(result.begin(), result.end(),
                                  [&](const QueryResult &v) { return deleted_.test(v.id) || !committed_.test(v.id); }),
                   result.end());
    }
    if (result.size() > k)
      result.resize(k);
    work.locks.query_total_ns += concurrent::steady_now_ns() - query_t0;
    ++work.locks.query_count;
    return result;
  }

  void DualUpdate::publish_delete_draft(const DeletePlans &plans,
                                        const std::map<uint64_t, std::vector<uint32_t>> &live_affected,
                                        const std::function<bool(uint32_t)> &dead, std::vector<double> &removed,
                                        uint32_t &removed_count, bool reuse_entry,
                                        const std::vector<Entry> &repaired_scores,
                                        const std::function<void()> &read_center_delta, uint32_t n,
                                        uint32_t frozen_count, IOStats &stats, double write_tokens) {
    const auto *diagnosis = options_.insertion_diagnosis;
    const bool protect = !options_.report_delete_indegree && (!diagnosis || diagnosis->protect_indegree);
#ifdef HVS_PROFILE_PHASES
    const auto write_begin = profile_now();
#endif

    auto draft = store_->versions()->draft();
    AtomicDegreeLedger::Transaction txn(ledger_);
    DegreeCounters counters{};
    Pending pending{this, txn, counters, {}, {}};

    std::vector<uint64_t> modified_pages;
    modified_pages.reserve(plans.size());

    // Read old topology pages in batches, build COW replacement pages, write to new physical slots.
    std::vector<std::unique_ptr<Page>> before_bufs, after_bufs;
    before_bufs.reserve(read_batch_pages);
    after_bufs.reserve(read_batch_pages);
    for (size_t i = 0; i < read_batch_pages; ++i) {
      before_bufs.push_back(std::make_unique<Page>(false));
      after_bufs.push_back(std::make_unique<Page>(false));
    }

    std::vector<DeletePlans::const_iterator> chunk;
    std::vector<uint64_t> numbers, versions;
    std::vector<Page *> read_ptrs;

    try {
      for (auto it = plans.begin(); it != plans.end();) {
        chunk.clear();
        numbers.clear();
        read_ptrs.clear();
        for (; it != plans.end() && chunk.size() < read_batch_pages; ++it) {
          read_ptrs.push_back(before_bufs[chunk.size()].get());
          numbers.push_back(it->first);
          chunk.push_back(it);
        }
        if (write_tokens > 0.0 && concurrent_hooks_ && concurrent_hooks_->acquire_update_tokens && !plans.empty()) {
          const double chunk_cost = write_tokens * double(chunk.size()) / double(plans.size());
          (void) concurrent_hooks_->acquire_update_tokens(chunk_cost);
        }
        store_->read_many(File::topology, numbers, read_ptrs, stats, versions);

        struct StagedReplacement {
          uint64_t logical;
          concurrent::PageSlots::Ref slot;
          concurrent::PageSlots::Buffer payload;
        };
        std::vector<StagedReplacement> replacements;
        std::vector<concurrent::PhysicalWrite> phys_writes;
        replacements.reserve(chunk.size());
        phys_writes.reserve(chunk.size());

        for (size_t i = 0; i < chunk.size(); ++i) {
          unsigned char *dst = after_bufs[i]->data();
          std::memcpy(dst, before_bufs[i]->data(), page_bytes);
          DegreeChanges undo;
          auto *previous = pending_;
          pending_ = &pending;
          try {
            for (const auto &row_plan : chunk[i]->second) {
              replace_neighbors(dst, row_plan.first, row_plan.second, undo);
              if (stale_masks_)
                pending_->refresh.emplace_back(row_plan.first, 0);
            }
          } catch (...) {
            pending_ = previous;
            throw;
          }
          pending_ = previous;

          auto payload = concurrent::PageSlots::make_staged_buffer(dst, page_bytes, page_bytes);
          auto slot = store_->acquire_physical_slot(File::topology, payload);
          phys_writes.push_back({slot->position(), payload->bytes.get()});
          replacements.push_back({numbers[i], std::move(slot), std::move(payload)});
          modified_pages.push_back(numbers[i]);
        }

        store_->write_physical_slots(File::topology, phys_writes, stats);
        ++stats.repair_write_rounds;
        stats.repair_write_max = std::max<uint64_t>(stats.repair_write_max, chunk.size());

        for (auto &rep : replacements) {
          rep.slot->mark_written(rep.payload);
          draft.replace(concurrent::PageFile::topology, rep.logical, std::move(rep.slot));
        }
      }

      require(txn.reserve([&](uint32_t id) { return protect && !deleted_.test(id); }),
              "consolidate draft cannot preserve incoming edges");
    } catch (...) {
      // Uncommitted draft + transaction automatically release all new physical slots and reservations.
      throw;
    }

#ifdef HVS_PROFILE_PHASES
    const auto entry_begin = profile_now();
    stats.consolidate_write_ns += entry_begin - write_begin;
#endif
    stats.reverse_graph_bytes = incoming_bytes();
    stats.cache_bytes = pq_cache_bytes();

    // Save mutable center/frontier state in case before_draft_publish throws before atomic publish.
    const auto saved_center1 = center1_;
    const auto saved_center2 = center2_;
    const auto saved_center_sum = center_sum_;
    const auto saved_center_count = center_count_;
    const auto saved_frontier = entry_frontier_;
    const auto saved_has_active = has_active_repair_frontier_;

    try {
      bool rebuild = false;
      for (auto id : entries())
        if (dead(id))
          rebuild = true;
      if (!center_sum_.empty()) {
        if (!reuse_entry)
          read_center_delta();
        for (size_t j = 0; j < removed.size(); ++j)
          center_sum_[j] -= removed[j];
        center_count_ -= removed_count;
        set_center(dead, stats);
      }
      if (options_.acar_angle) {
        refresh_repair_entries(live_affected, dead, stats, reuse_entry ? &repaired_scores : nullptr);
      } else if (rebuild) {
        rebuild_entries(stats);
      } else if (!center_sum_.empty()) {
        // Compute rescored frontier locally without calling publish_point on the old epoch.
        const auto ids = entries();
        std::vector<Entry> frontier;
        for (auto id : ids) {
          if (deleted_.test(id))
            continue;
          const auto xy = copy_coordinates_for_audit(id, stats);
          frontier.push_back({id, center_distance(xy.data(), center1_.data(), d1_),
                              center_distance(xy.data() + d1_, center2_.data(), d2_)});
        }
        if (!frontier.empty()) {
          std::unique_lock<std::shared_mutex> guard(entry_mutex_);
          entry_frontier_ = builder_entry_frontier(std::move(frontier));
        }
      }

      auto nav = make_navigation(entry_frontier_, center1_, center2_, published_pq_positions_);
      draft.set_navigation(std::move(nav));
      draft.set_extent(n);

      if (concurrent_hooks_ && concurrent_hooks_->before_draft_publish)
        concurrent_hooks_->before_draft_publish(draft.base_generation());

      auto old_lease = store_->versions()->publish_with_lease(std::move(draft));
      require(old_lease.valid(), "consolidate draft publish conflict");

      // Collect the exact set of deleted IDs newly consolidated by this batch before marking consolidated_.
      std::vector<uint32_t> newly_consolidated;
      if (options_.reclaim_slots) {
        for (uint32_t id = 0; id < n; ++id)
          if (committed_.test(id) && dead(id) && !consolidated(id))
            newly_consolidated.push_back(id);
      }

      // Post-publish metadata commit (old generation stays pinned by old_lease until arm_retire).
      txn.commit();
      update_incoming(pending.reverse, stats);
      for (const auto &[id, mask] : pending.refresh)
        stale_masks_[id].store(mask, std::memory_order_relaxed);
      if (stale_masks_) {
        for (uint32_t id : newly_consolidated)
          stale_masks_[id].store(0, std::memory_order_release);
      }
      store_->bump_logical_versions(File::topology, modified_pages);

      for (uint32_t id = 0; id < n; ++id)
        if (dead(id))
          consolidated_[id].store(true, std::memory_order_release);
      merged_count_.store(frozen_count, std::memory_order_release);

      if (options_.reclaim_slots && !newly_consolidated.empty()) {
        // Verify Condition 3: incoming table, stale masks, and indegree ledger have zero residuals.
        for (uint32_t id : newly_consolidated) {
          require(ledger_.count(id) == 0, "reclaimed slot still has positive indegree");
          if (stale_masks_)
            require(stale_masks_[id].load(std::memory_order_acquire) == 0, "reclaimed slot still has stale mask");
        }
        if (!incoming_.empty()) {
          std::lock_guard<std::mutex> ilock(incoming_mutex_);
          for (uint32_t id : newly_consolidated)
            require(incoming_[id].empty(), "reclaimed slot still has incoming neighbors");
        }
        auto pool = reclaim_pool_;
        const size_t batch_sz = newly_consolidated.size();
        pool->pending_count.fetch_add(batch_sz, std::memory_order_release);
        // Condition 1 (batch switched) + Condition 3 (residuals cleared) are done;
        // arm_retire defers entry into free_ids until Condition 2 (all pre-switch queries finish).
        old_lease.arm_retire([pool = std::move(pool), ids = std::move(newly_consolidated)]() {
          {
            std::lock_guard<std::mutex> rlock(pool->mutex);
            for (uint32_t id : ids)
              pool->free_ids.push_back(id);
          }
          pool->pending_count.fetch_sub(ids.size(), std::memory_order_release);
          pool->total_reclaimed.fetch_add(ids.size(), std::memory_order_release);
        });
      }
    } catch (...) {
      center1_ = saved_center1;
      center2_ = saved_center2;
      center_sum_ = saved_center_sum;
      center_count_ = saved_center_count;
      {
        std::unique_lock<std::shared_mutex> guard(entry_mutex_);
        entry_frontier_ = saved_frontier;
      }
      has_active_repair_frontier_ = saved_has_active;
      throw;
    }
#ifdef HVS_PROFILE_PHASES
    stats.consolidate_entry_ns += profile_now() - entry_begin;
#endif
  }

  void DualUpdate::repack_pq(IOStats &stats, size_t extra_tail_slots) {
    require(options_.concurrent_query && !options_.pq_sparse && !options_.pq_cache_percent &&
                !options_.update_cache_mib,
            "repack_pq requires concurrent_query without sparse PQ or hot cache");
    std::unique_lock<std::shared_mutex> upd(update_mutex_);
    require(!failed_batch_, "repack_pq after failed update batch");
    std::unique_lock<std::shared_mutex> merge(merge_mutex_);

    const uint32_t n = allocated();
    const bool skip_deleted = options_.reclaim_slots;
    uint32_t live_count = 0;
    if (skip_deleted) {
      for (uint32_t id = 0; id < n; ++id)
        if (committed_.test(id) && !deleted_.test(id))
          ++live_count;
    } else {
      live_count = n;
    }
    const uint64_t new_slot_count = uint64_t(live_count) + extra_tail_slots;
    require(new_slot_count <= options_.max_points, "repack_pq extra_tail_slots exceeds max_points");

    IOStats ignored;
    const auto graph = audit_topology(ignored);
    std::vector<uint32_t> order;
    order.reserve(live_count);
    std::vector<uint8_t> seen(n, 0);
    auto visit = [&](uint32_t id) {
      require(id < seen.size(), "invalid BFS ID during online PQ repack");
      if (skip_deleted && (!committed_.test(id) || deleted_.test(id)))
        return;
      if (!seen[id]) {
        seen[id] = 1;
        order.push_back(id);
      }
    };
    size_t head = 0;
    auto drain = [&]() {
      while (head < order.size())
        for (uint32_t target : graph[order[head++]])
          visit(target);
    };
    for (uint32_t entry : entries())
      visit(entry);
    drain();
    for (uint32_t id = 0; id < n; ++id) {
      visit(id);
      drain();
    }
    require(order.size() == live_count, "online PQ repack BFS count mismatch");

    // Read current PQ image into a temporary buffer in batches.
    const uint64_t old_pq_pages = store_->initialized_page_count(File::pq);
    const unsigned pq_bytes = store_->page_length(File::pq);
    std::vector<unsigned char> old_pq_data(old_pq_pages * pq_bytes, 0);
    {
      std::vector<std::unique_ptr<Page>> bufs;
      bufs.reserve(read_batch_pages);
      for (size_t i = 0; i < read_batch_pages; ++i)
        bufs.push_back(std::make_unique<Page>(false));
      std::vector<uint64_t> nums, vers;
      std::vector<Page *> ptrs;
      for (uint64_t first = 0; first < old_pq_pages; first += read_batch_pages) {
        const size_t count = static_cast<size_t>(std::min<uint64_t>(read_batch_pages, old_pq_pages - first));
        nums.clear();
        ptrs.clear();
        for (size_t i = 0; i < count; ++i) {
          nums.push_back(first + i);
          ptrs.push_back(bufs[i].get());
        }
        store_->read_many(File::pq, nums, ptrs, stats, vers);
        for (size_t i = 0; i < count; ++i)
          std::memcpy(old_pq_data.data() + (first + i) * pq_bytes, bufs[i]->data(), pq_bytes);
      }
    }

    // Build new PQ position map and repacked PQ pages.
    // When reclaim_slots is enabled, only live nodes occupy [0, live_count);
    // reclaimed/deleted IDs get contiguous tail slots [live_count, n) in FIFO pop order
    // so subsequent reused inserts append sequentially without modifying published_pq_positions_.
    auto new_pos = std::make_shared<std::vector<uint32_t>>(options_.max_points);
    const uint64_t new_pq_pages = page_count_for(new_slot_count, pq_per_page_);
    std::vector<unsigned char> new_pq_data(new_pq_pages * pq_bytes, 0);
    std::vector<uint8_t> assigned(options_.max_points, 0);
    for (uint32_t rank = 0; rank < live_count; ++rank) {
      const uint32_t id = order[rank];
      const uint32_t old_slot = pq_position(id);
      const uint32_t dst_slot = rank;
      require(size_t(old_slot + 1) * 128 <= old_pq_data.size(), "old PQ slot out of bounds");
      require(size_t(dst_slot + 1) * 128 <= new_pq_data.size(), "new PQ slot out of bounds");
      std::memcpy(new_pq_data.data() + size_t(dst_slot) * 128, old_pq_data.data() + size_t(old_slot) * 128, 128);
      (*new_pos)[id] = dst_slot;
      assigned[id] = 1;
    }
    uint32_t tail_slot = live_count;
    if (skip_deleted && reclaim_pool_) {
      std::lock_guard<std::mutex> rlock(reclaim_pool_->mutex);
      for (uint32_t fid : reclaim_pool_->free_ids) {
        if (fid < n && !assigned[fid]) {
          (*new_pos)[fid] = tail_slot++;
          assigned[fid] = 1;
        }
      }
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (!assigned[id]) {
        (*new_pos)[id] = tail_slot++;
        assigned[id] = 1;
      }
    }
    for (uint32_t id = n; id < options_.max_points; ++id)
      (*new_pos)[id] = tail_slot++;
    require(tail_slot == options_.max_points, "bijective PQ position assignment mismatch");

    auto draft = store_->versions()->draft();
    draft.resize(concurrent::PageFile::pq, new_pq_pages);

    struct RepackPage {
      uint64_t logical;
      concurrent::PageSlots::Ref slot;
      concurrent::PageSlots::Buffer payload;
    };
    std::vector<RepackPage> batch;
    std::vector<concurrent::PhysicalWrite> writes;
    batch.reserve(read_batch_pages);
    writes.reserve(read_batch_pages);

    if (options_.repack_prealloc_pq) {
      const auto pq_slots = store_->slot_counts(File::pq);
      store_->preallocate_backing(File::pq, pq_slots.extent + new_pq_pages);
    }

    const auto write_t0 = std::chrono::steady_clock::now();
    uint64_t write_bytes_done = 0;
    auto flush_repack = [&] {
      if (batch.empty())
        return;
      store_->write_physical_slots(File::pq, writes, stats);
      write_bytes_done += uint64_t(batch.size()) * pq_bytes;
      for (auto &item : batch) {
        item.slot->mark_written(item.payload);
        draft.replace(concurrent::PageFile::pq, item.logical, std::move(item.slot));
      }
      batch.clear();
      writes.clear();
      if (options_.repack_write_mib_per_s > 0.0) {
        const double target_s = (double(write_bytes_done) / (1024.0 * 1024.0)) / options_.repack_write_mib_per_s;
        const auto target_tp = write_t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                              std::chrono::duration<double>(target_s));
        const auto now_tp = std::chrono::steady_clock::now();
        if (target_tp > now_tp)
          std::this_thread::sleep_until(target_tp);
      }
    };

    for (uint64_t p = 0; p < new_pq_pages; ++p) {
      auto payload = concurrent::PageSlots::make_staged_buffer(new_pq_data.data() + p * pq_bytes, pq_bytes, pq_bytes);
      auto slot = store_->acquire_physical_slot(File::pq, payload);
      writes.push_back({slot->position(), payload->bytes.get()});
      batch.push_back({p, std::move(slot), std::move(payload)});
      if (batch.size() == read_batch_pages)
        flush_repack();
    }
    flush_repack();

    auto nav = make_navigation(entry_frontier_, center1_, center2_, new_pos);
    draft.set_navigation(std::move(nav));
    draft.set_extent(n);

    if (concurrent_hooks_ && concurrent_hooks_->before_draft_publish)
      concurrent_hooks_->before_draft_publish(draft.base_generation());

    require(store_->versions()->publish(std::move(draft)), "repack_pq draft publish conflict");

    published_pq_positions_ = new_pos;
    pq_positions_ = *new_pos;
    store_->set_initialized_pages(File::pq, new_pq_pages);
    std::vector<uint64_t> all_pq_pages(new_pq_pages);
    std::iota(all_pq_pages.begin(), all_pq_pages.end(), 0ULL);
    store_->bump_logical_versions(File::pq, all_pq_pages);
  }

}  // namespace hvs_update

#endif  // HVS_CONCURRENT_QUERY
