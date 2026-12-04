#include "dual_update.h"
#include "entry_frontier.h"
#include "beam_search.h"
#include "profile_scope.h"
#include "repair_distance.h"
#include "ssd_index.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <thread>
#include <time.h>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <omp.h>
#include <tsl/robin_map.h>

namespace hvs_update {
  namespace {
    void require(bool value, const char *message) {
      if (!value)
        throw std::runtime_error(message);
    }
    template<typename T>
    T get(std::istream &in) {
      T value;
      require(bool(in.read(reinterpret_cast<char *>(&value), sizeof(value))), "truncated update state");
      return value;
    }
    template<typename T>
    void put(std::ostream &out, T value) {
      require(bool(out.write(reinterpret_cast<const char *>(&value), sizeof(value))), "snapshot write");
    }
    uint64_t pages(uint64_t n, uint64_t per_page) {
      require(per_page > 0, "record exceeds an 8192-byte page");
      return (n + per_page - 1) / per_page;
    }
#ifdef HVS_PROFILE_PHASES
    uint64_t thread_cpu_ns() {
      timespec now{};
      require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0, "cannot read thread CPU time");
      return uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
    }
    class RepairProbe {
      bool enabled_;
      IOStats &stats_;
      RepairStep prior_;

      RepairStep snapshot() const {
        RepairStep out;
        out.cpu_ns = thread_cpu_ns();
        out.wall_ns = profile_now();
        out.lock_ns = stats_.page_lock_wait_ns;
        for (unsigned f = 0; f < file_count; ++f) {
          out.read_ns[f] = stats_.read_io_ns[f];
          out.rounds[f] = stats_.media_rounds[f];
          out.requests[f] = stats_.media_requests[f];
        }
        return out;
      }

     public:
      RepairProbe(bool enabled, IOStats &stats) : enabled_(enabled), stats_(stats) {
        reset();
      }
      void reset() {
        if (enabled_)
          prior_ = snapshot();
      }
      void take(RepairStep &step) {
        if (!enabled_)
          return;
        const auto now = snapshot();
        step.cpu_ns += now.cpu_ns - prior_.cpu_ns;
        step.wall_ns += now.wall_ns - prior_.wall_ns;
        step.lock_ns += now.lock_ns - prior_.lock_ns;
        for (unsigned f = 0; f < file_count; ++f) {
          step.read_ns[f] += now.read_ns[f] - prior_.read_ns[f];
          step.rounds[f] += now.rounds[f] - prior_.rounds[f];
          step.requests[f] += now.requests[f] - prior_.requests[f];
        }
        prior_ = now;
      }
    };
#endif
    HVS_CYCLE_BOUNDARY float l2(const float *a, const float *b, unsigned n) {
      return repair_distance::scalar(a, b, n);
    }
    HVS_CYCLE_BOUNDARY DistancePair pq_l2(pipeann::FixedChunkPQTable<float> &x, pipeann::FixedChunkPQTable<float> &y,
                                          const uint8_t *left, const uint8_t *right) {
      float a, b;
      x.compute_distances_alltoall(left, right, &a, 1);
      y.compute_distances_alltoall(left + 64, right + 64, &b, 1);
      return {std::sqrt(std::max(0.f, a)), std::sqrt(std::max(0.f, b))};
    }
    // Same batched PQ primitives and chunk accumulation order as Engine::traverse.
    struct DualPQScorer {
      struct Buffers {
        std::vector<float> t1, t2, e, g;
        std::vector<uint8_t> packed1, packed2;
        std::vector<const uint8_t *> codes;
        std::vector<DistancePair> out;
      };
      std::function<void(const std::vector<unsigned> &, std::vector<const uint8_t *> &)> gather;
      unsigned c1, c2;
      IOStats *profile;
      Buffers &buffers;
      bool direct;
      DualPQScorer(pipeann::FixedChunkPQTable<float> &p1, pipeann::FixedChunkPQTable<float> &p2,
                   std::function<void(const std::vector<unsigned> &, std::vector<const uint8_t *> &)> load, unsigned ca,
                   unsigned cb, const float *x, const float *y, Buffers &scratch, bool resident,
                   IOStats *detail = nullptr)
          : gather(std::move(load)), c1(ca), c2(cb), profile(detail), buffers(scratch), direct(resident) {
        buffers.t1.resize(ca * 256);
        buffers.t2.resize(cb * 256);
#ifdef HVS_PROFILE_PHASES
        ProfileScope measure(profile ? &profile->pq_table_ns : nullptr);
#endif
        p1.populate_chunk_distances(x, buffers.t1.data());
        p2.populate_chunk_distances(y, buffers.t2.data());
      }
      const std::vector<DistancePair> &operator()(const std::vector<unsigned> &ids) {
        auto &out = buffers.out;
        out.clear();
        if (ids.empty())
          return out;
        auto &b = buffers;
        b.e.resize(ids.size());
        b.g.resize(ids.size());
        b.codes.clear();
        gather(ids, b.codes);
        if (!direct) {
          b.packed1.resize(ids.size() * c1);
          b.packed2.resize(ids.size() * c2);
          for (size_t j = 0; j < ids.size(); ++j) {
            std::memcpy(b.packed1.data() + j * c1, b.codes[j], c1);
            std::memcpy(b.packed2.data() + j * c2, b.codes[j] + c1, c2);
          }
        }
#ifdef HVS_PROFILE_PHASES
        ProfileScope measure(profile ? &profile->pq_lookup_ns : nullptr);
#endif
        if (direct) {
          // Match pq_dist_lookup's ascending chunk order for each accumulator.
          auto lookup = [&](unsigned offset, unsigned chunks, const auto &table, auto &distances) {
            std::fill(distances.begin(), distances.end(), 0.f);
            for (unsigned chunk = 0; chunk < chunks; ++chunk) {
              const auto *values = table.data() + 256 * chunk;
              if (chunk + 1 < chunks)
                prefetch_chunk_dists(values + 256);
              for (size_t j = 0; j < ids.size(); ++j)
                distances[j] += values[b.codes[j][offset + chunk]];
            }
          };
          lookup(0, c1, b.t1, b.e);
          lookup(c1, c2, b.t2, b.g);
        } else {
          pq_dist_lookup(b.packed1.data(), ids.size(), c1, b.t1.data(), b.e.data());
          pq_dist_lookup(b.packed2.data(), ids.size(), c2, b.t2.data(), b.g.data());
        }
        out.reserve(ids.size());
        for (size_t j = 0; j < ids.size(); ++j)
          out.emplace_back(std::sqrt(std::max(0.f, b.e[j])), std::sqrt(std::max(0.f, b.g[j])));
        return out;
      }
    };
    // Lazily compute only the centroid entries actually referenced by this
    // source's candidates. Keep the same chunk and accumulation order as ADC.
    struct RepairADC {
      struct Lane {
        std::vector<float> centered, lut;
        std::vector<uint32_t> epoch;
        uint32_t generation = 0;
        void reset(const pipeann::FixedChunkPQTable<float> &table,
                   const float *source) {
          centered.resize(table.ndims);
          lut.resize(table.n_chunks * 256);
          epoch.resize(lut.size());
          if (++generation == 0) {
            std::fill(epoch.begin(), epoch.end(), 0);
            ++generation;
          }
          for (size_t d = 0; d < centered.size(); ++d) {
            const auto j = table.rearrangement[d];
            centered[d] = source[j] - table.centroid[j];
          }
        }
        float distance(const pipeann::FixedChunkPQTable<float> &table,
                       const uint8_t *code) {
          float squared = 0;
          for (size_t c = 0; c < table.n_chunks; ++c) {
            const size_t entry = 256 * c + code[c];
            if (epoch[entry] != generation) {
              float chunk = 0;
              const auto *pivot =
                  table.tables + uint64_t(code[c]) * table.ndims;
              for (size_t d = table.chunk_offsets[c];
                   d < table.chunk_offsets[c + 1]; ++d) {
                const double delta = pivot[d] - centered[d];
                chunk += float(delta * delta);
              }
              lut[entry] = chunk;
              epoch[entry] = generation;
            }
            squared += lut[entry];
          }
          return std::sqrt(std::max(0.f, squared));
        }
      } x, y;
    };
    void finite_vector(const float *x, unsigned n) {
      for (unsigned j = 0; j < n; ++j)
        require(std::isfinite(x[j]), "non-finite vector");
    }
    void pareto_rank(std::vector<pipeann::NeighborH> &pool, std::vector<pipeann::NeighborH> &ranked, unsigned limit,
                     IOStats *detail) {
#ifdef HVS_PROFILE_PHASES
      ProfileScope measure(detail ? &detail->pareto_ns : nullptr);
#endif
      std::sort(pool.begin(), pool.end());
      ranked.clear();
      int layer = 0;
      while (!pool.empty() && ranked.size() < limit) {
        float minimum = std::numeric_limits<float>::max();
        size_t remaining = 0;
        for (auto point : pool) {
          if (point.distance1 < minimum) {
            minimum = point.distance1;
            point.layer = layer;
            ranked.push_back(point);
          } else
            pool[remaining++] = point;
        }
        pool.resize(remaining);
        ++layer;
      }
      if (ranked.size() > limit)
        ranked.resize(limit);
      pool.swap(ranked);
    }
    std::vector<pipeann::NeighborH> pareto_order(std::vector<pipeann::NeighborH> pool, unsigned limit,
                                                 IOStats *detail = nullptr) {
      std::vector<pipeann::NeighborH> scratch;
      pareto_rank(pool, scratch, limit, detail);
      return pool;
    }
  }  // namespace

  // A context is owned by one query/update. Version checks prevent a pre-append
  // private page from hiding a newly committed record on that same page.
  struct DualUpdate::RepairCoordinates {
    static constexpr auto missing = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> offset;
    std::vector<uint64_t> loaded;
    std::unique_ptr<unsigned char, decltype(&std::free)> buffer{ nullptr,
                                                                 &std::free };
    size_t capacity = 0;

    size_t page_len = page_bytes;
    explicit RepairCoordinates(size_t pages, size_t len = page_bytes) : offset(pages, missing), page_len(len) {}
    void preload(PageStore &store, const std::vector<uint64_t> &pages,
                 IOStats &stats) {
      for (auto page : loaded)
        offset[page] = missing;
      const auto bytes = pages.size() * page_len;
      if (bytes > capacity) {
        buffer.reset();
        void *aligned = nullptr;
        require(::posix_memalign(&aligned, page_bytes, bytes) == 0,
                "allocate coordinate repair block");
        buffer.reset(static_cast<unsigned char *>(aligned));
        capacity = bytes;
      }
      for (size_t i = 0; i < pages.size(); ++i)
        offset[pages[i]] = i;
      const auto start = profile_now();
      store.read_quiescent_coordinates(pages, buffer.get(), stats);
      stats.repair_block_read_ns += profile_now() - start;
      stats.repair_block_peak_bytes =
          std::max<uint64_t>(stats.repair_block_peak_bytes, capacity);
      ++stats.repair_blocks;
      loaded = pages;
    }
    const unsigned char *read(uint64_t page) const {
      require(page < offset.size() && offset[page] != missing,
              "topology planner omitted a repair coordinate");
      return buffer.get() + uint64_t(offset[page]) * page_len;
    }
  };

  struct DualUpdate::Context {
    struct Cached {
      std::unique_ptr<Page> page;
      uint64_t version;
    };
    struct FileScratch {
      tsl::robin_map<uint64_t, size_t> current;
      std::vector<Cached> slots;
      size_t used = 0;

      size_t acquire() {
        if (used == slots.size())
          slots.push_back({std::make_unique<Page>(false), 0});
        return used++;
      }
      void reset() {
        current.clear();
        used = 0;
      }
    };
    struct Scratch {
      FileScratch files[file_count];
      tsl::robin_map<uint32_t, size_t> vector_index;
      std::deque<std::vector<float>> vectors;
      size_t vectors_used = 0;
      std::vector<uint64_t> ordered, missing, versions;
      std::vector<uint64_t> pq_pages, candidate_pages;
      std::vector<Page *> buffers;
      std::vector<size_t> slots;
      std::vector<unsigned> fresh, frontier, candidate_ids, selected_ids;
      std::vector<pipeann::NeighborH> candidates, ranked, observed;
      std::vector<Edge> row;
      tsl::robin_set<uint64_t> seen;
      DualPQScorer::Buffers scoring;
      RepairADC repair_adc;
      tsl::robin_set<uint32_t> repair_pq_ids;
      bool active = false;
      void reset_vectors() {
        vector_index.clear();
        vectors_used = 0;
      }
    };
    static thread_local Scratch thread_scratch;
    std::unique_ptr<Scratch> nested;
    Scratch &scratch;
    PageStore &store;
    IOStats &stats;
    const RepairCoordinates *repair_coordinates;
    bool simd_repair = false;
    explicit Context(PageStore &s, IOStats &io,
                     const RepairCoordinates *resident = nullptr)
        : nested(thread_scratch.active ? std::make_unique<Scratch>() : nullptr),
          scratch(nested ? *nested : thread_scratch), store(s), stats(io),
          repair_coordinates(resident) {
      scratch.active = true;
    }
    ~Context() {
      for (auto &file : scratch.files)
        file.reset();
      scratch.reset_vectors();
      scratch.active = false;
    }

    void prefetch(File file, const std::vector<uint64_t> &numbers) {
      if (repair_coordinates && file == File::coordinates)
        return;
      unsigned f = static_cast<unsigned>(file);
      auto &lane = scratch.files[f];
      auto &ordered = scratch.ordered;
      ordered.assign(numbers.begin(), numbers.end());
      std::sort(ordered.begin(), ordered.end());
      ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
      stats.duplicate_prefetch[f] += numbers.size() - ordered.size();
      scratch.missing.clear();
      scratch.buffers.clear();
      scratch.slots.clear();
      for (auto number : ordered) {
        auto i = lane.current.find(number);
        if (i != lane.current.end() && lane.slots[i->second].version == store.version(file, number)) {
          ++stats.private_hits[f];
          continue;
        }
        const auto slot = lane.acquire();
        scratch.missing.push_back(number);
        scratch.slots.push_back(slot);
        scratch.buffers.push_back(lane.slots[slot].page.get());
      }
      store.read_many(file, scratch.missing, scratch.buffers, stats, scratch.versions);
      for (size_t i = 0; i < scratch.missing.size(); ++i) {
        const auto slot = scratch.slots[i];
        lane.slots[slot].version = scratch.versions[i];
        lane.current[scratch.missing[i]] = slot;
      }
    }
    const unsigned char *read(File file, uint64_t number) {
      if (repair_coordinates && file == File::coordinates)
        return repair_coordinates->read(number);
      const auto f = static_cast<unsigned>(file);
      auto &lane = scratch.files[f];
      auto old = lane.current.find(number);
      if (old != lane.current.end() && lane.slots[old->second].version == store.version(file, number)) {
        ++stats.private_hits[f];
        return lane.slots[old->second].page->data();
      }
      // Older versions remain alive until this operation ends, even when a
      // caller still holds a pointer into the previous version of this page.
      const auto slot = lane.acquire();
      auto &fresh = lane.slots[slot];
      fresh.version = store.read(file, number, *fresh.page, stats);
      lane.current[number] = slot;
      return fresh.page->data();
    }
    std::vector<float> &coordinate_slot(uint32_t id) {
      if (scratch.vectors_used == scratch.vectors.size())
        scratch.vectors.emplace_back();
      scratch.vector_index[id] = scratch.vectors_used;
      return scratch.vectors[scratch.vectors_used++];
    }
    void reset_coordinates() {
      scratch.reset_vectors();
      scratch.files[static_cast<unsigned>(File::coordinates)].reset();
    }
  };
  thread_local DualUpdate::Context::Scratch DualUpdate::Context::thread_scratch;

  Options DualUpdate::resolve(const std::string &dir, Options options) {
    std::ifstream in(dir + "/index.meta", std::ios::binary);
    require(bool(in), "missing compact index.meta");
    uint32_t n = get<uint32_t>(in);
    require(n > 0 && n < std::numeric_limits<uint32_t>::max() / 2, "invalid initial count");
    if (!options.max_points)
      options.max_points = n + (n + 1) / 2;
    require(options.max_points >= n && options.max_points < std::numeric_limits<uint32_t>::max() - 1,
            "max-points below initial count or outside ID range");
    require(options.L_ins && options.C_ins && options.C_ins <= options.L_ins && options.degree == 40 &&
                options.base_graph == "B" && options.consolidate_ratio > 0 && options.consolidate_ratio <= 1,
            "unsupported update options");
    require(options.pq_page_bytes == page_bytes || options.pq_page_bytes == 4096, "unsupported PQ page length");
    require(options.coord_page_bytes == page_bytes || options.coord_page_bytes == 4096,
            "unsupported coordinate page length");
    require(!options.scan_live_center || !options.center_state.empty(), "live center scan needs initial state");
    require(options.deferred_backlinks <= 3 &&
                (options.deferred_backlinks <= 1 || options.acar_angle) &&
                (options.stale_state.empty() || options.deferred_backlinks),
            "invalid deferred backlink configuration");
    require(!options.repair_expand_deleted_only || options.acar_angle, "cached deletion expansion requires CA-PFR");
    require(!options.repair_expand_limit || options.expanded_only_prefilter,
            "expansion limit requires expanded-only prefilter");
    require(!options.repair_expand_all_tiers || options.repair_expand_deleted_only,
            "all-tier expansion requires the cached deletion path");
    require(!options.repair_skip_incoming || options.acar_angle, "skipping the reverse table requires CA-PFR");
    require(!options.expanded_only_prefilter ||
                (options.acar_angle && options.delete_prefilter),
            "expanded-only prefilter requires CA-PFR");
    require(!options.repair_block_mib ||
                (!options.repair_pq && !options.edge_distances &&
                 !options.pq_order.empty()),
            "block repair requires mapped BFS PQ and unstored edge distances");
    require(options.repair_coordinate_trace.empty() ||
                (options.dram && options.exact_reprune &&
                 !options.repair_block_mib),
            "coordinate trace is for pointwise exact DRAM repair");
    require(options.repair_mixed <= 2 &&
                (!options.repair_mixed ||
                 (!options.repair_pq && !options.edge_distances &&
                  !options.repair_block_mib)),
            "invalid mixed repair distance");
    require(!options.repair_plan_only ||
                (options.dram && options.repair_mixed == 1),
            "repair estimates require mixed ADC in DRAM");
    require(!options.repair_expand_adc || (options.acar_angle && options.exact_reprune && !options.repair_mixed &&
                                           !options.repair_block_mib && !options.edge_distances),
            "ADC expansion requires pointwise exact CA-PFR repair");
    return options;
  }

  DualUpdate::DualUpdate(const std::string &dir, Options options)
      : options_(resolve(dir, options)), directory_(dir), committed_(options_.max_points),
        deleted_(options_.max_points), accounted_(options_.max_points), next_id_(0), ledger_(options_.max_points) {
    std::ifstream meta(dir + "/index.meta", std::ios::binary);
    query_distance_.reset(pipeann::get_distance_function<float>(pipeann::Metric::L2));
    initial_ = get<uint32_t>(meta);
    d1_ = get<uint32_t>(meta);
    d2_ = get<uint32_t>(meta);
    require(get<uint32_t>(meta) == options_.degree, "degree mismatch");
    require(get<uint32_t>(meta) == 2, "update needs Merge-2 metadata");
    record_bytes_ = 4 + (options_.edge_distances ? 16 : 8) * options_.degree;
    topo_per_page_ = page_bytes / record_bytes_;
    require(get<uint64_t>(meta) == topo_per_page_, "topology packing mismatch");
    require(d1_ && d2_ && uint64_t(d1_ + d2_) * 4 <= page_bytes, "unsupported dimensions");
    coord_per_page_ = options_.coord_page_bytes / (uint64_t(d1_ + d2_) * 4);
    require(coord_per_page_ >= 1 && (uint64_t(d1_ + d2_) * 4) * coord_per_page_ == options_.coord_page_bytes,
            "coordinate record does not tile coordinate page evenly");
    unsigned ne = get<uint32_t>(meta);
    require(ne > 0 && ne <= initial_, "invalid entry set");
    std::vector<uint32_t> initial_entries;
    for (unsigned j = 0; j < ne; ++j) {
      auto id = get<uint32_t>(meta);
      require(id < initial_, "entry outside initial count");
      initial_entries.push_back(id);
    }
    chunks1_ = chunks2_ = 64;
    pq1_.load_pq_centroid_bin((dir + "/emb_pq_pivots.bin").c_str(), chunks1_);
    pq2_.load_pq_centroid_bin((dir + "/loc_pq_pivots.bin").c_str(), chunks2_);
    require(pq1_.get_dim() == d1_ && pq2_.get_dim() == d2_, "codebook dimension mismatch");
    topology_loc_ = std::make_unique<uint32_t[]>(options_.max_points);
    coordinate_loc_ = std::make_unique<uint32_t[]>(options_.max_points);
    tags_ = std::make_unique<std::atomic<uint64_t>[]>(options_.max_points);
    consolidated_ = std::make_unique<std::atomic<bool>[]>(options_.max_points);
    for (uint32_t id = 0; id < options_.max_points; ++id) {
      topology_loc_[id] = coordinate_loc_[id] = id;
      tags_[id].store(0, std::memory_order_relaxed);
      consolidated_[id].store(false, std::memory_order_relaxed);
    }
    tag_to_id_.reserve(options_.max_points);
    if (!options_.initial_tags.empty()) {
      std::ifstream tags(options_.initial_tags, std::ios::binary);
      std::vector<uint64_t> raw_tags(initial_);
      require(bool(tags.read(reinterpret_cast<char *>(raw_tags.data()), uint64_t(initial_) * sizeof(uint64_t))) &&
                  tags.peek() == EOF,
              "invalid initial tag file");
      for (uint32_t id = 0; id < initial_; ++id)
        tags_[id].store(raw_tags[id], std::memory_order_relaxed);
    }
    for (uint32_t id = 0; id < initial_; ++id) {
      if (options_.initial_tags.empty())
        tags_[id].store(id, std::memory_order_relaxed);
      require(tag_to_id_.emplace(tags_[id].load(std::memory_order_relaxed), id).second, "duplicate initial tag");
      committed_.set(id);
      accounted_.set(id);
    }
    next_id_.store(initial_, std::memory_order_release);
    if (!options_.initial_deleted.empty()) {
      std::ifstream in(options_.initial_deleted, std::ios::binary);
      require(bool(in), "missing checkpoint deletions");
      const auto count = get<uint32_t>(in);
      require(count < initial_, "invalid checkpoint deletion count");
      for (uint32_t i = 0; i < count; ++i) {
        const auto id = get<uint32_t>(in);
        require(id < initial_ && !deleted_.test(id), "invalid checkpoint deleted ID");
        deleted_.set(id);
        consolidated_[id].store(true, std::memory_order_relaxed);
      }
      require(in.peek() == EOF, "trailing checkpoint deletions");
      marked_count_.store(count);
      merged_count_.store(count);
    }
    std::ifstream centers(dir + "/centers.bin", std::ios::binary);
    require(bool(centers) && get<uint32_t>(centers) == 1 && get<uint32_t>(centers) == d1_ + d2_,
            "missing immutable build centers");
    center1_.resize(d1_);
    center2_.resize(d2_);
    require(bool(centers.read(reinterpret_cast<char *>(center1_.data()), d1_ * 4)) &&
                bool(centers.read(reinterpret_cast<char *>(center2_.data()), d2_ * 4)) && centers.peek() == EOF,
            "invalid center file");
    if (!options_.center_state.empty()) {
      std::ifstream in(options_.center_state, std::ios::binary);
      require(bool(in) && get<uint32_t>(in) == d1_ + d2_, "invalid center-state dimensions");
      center_count_ = get<uint32_t>(in);
      require(center_count_ && center_count_ == initial_ - marked_count_.load(), "invalid center-state count");
      const auto active = get<uint32_t>(in);
      require(active <= 1, "invalid ACTIVE frontier state");
      has_active_repair_frontier_ = active;
      center_sum_.resize(d1_ + d2_);
      require(bool(in.read(reinterpret_cast<char *>(center_sum_.data()), center_sum_.size() * sizeof(double))) &&
                  in.peek() == EOF, "invalid center sums");
      IOStats stats;
      set_center({}, stats);
    }
    pq_per_page_ = options_.pq_page_bytes / 128;
    uint64_t pq_capacity = options_.max_points;
    require(!options_.pq_sparse || !options_.pq_order.empty(), "sparse PQ needs an ID-to-slot map");
    if (!options_.pq_order.empty()) {
      const auto bytes = std::filesystem::file_size(dir + "/pq.pages");
      require(bytes % options_.pq_page_bytes == 0, "PQ extent is not page-aligned");
      const auto initial_slots = options_.pq_sparse ? bytes / 128 : initial_;
      require(initial_slots >= initial_ &&
                  initial_slots + options_.max_points - initial_ < std::numeric_limits<uint32_t>::max(),
              "PQ slot extent does not fit in uint32");
      pq_positions_.resize(options_.max_points);
      std::iota(pq_positions_.begin() + initial_, pq_positions_.end(), initial_);
      std::ifstream mapping(options_.pq_order, std::ios::binary);
      require(bool(mapping.read(reinterpret_cast<char *>(pq_positions_.data()), initial_ * sizeof(uint32_t))) &&
                  mapping.peek() == EOF,
              "invalid PQ position file length");
      std::vector<uint64_t> used(pages(initial_slots, pq_per_page_));
      for (uint32_t id = 0; id < initial_; ++id) {
        const auto pos = pq_positions_[id];
        require(pos < initial_slots, "PQ mapped slot exceeds the file");
        auto &mask = used[pos / pq_per_page_];
        const auto bit = uint64_t(1) << (pos % pq_per_page_);
        require(!(mask & bit), "PQ position map contains duplicate slots");
        mask |= bit;
      }
      if (options_.pq_sparse) {
        pq_reserved_pages_ = used.size();
        pq_occupied_ = std::make_unique<std::atomic<uint64_t>[]>(pq_reserved_pages_);
        for (uint32_t page = 0; page < pq_reserved_pages_; ++page)
          pq_occupied_[page].store(used[page], std::memory_order_relaxed);
        next_pq_append_.store(initial_slots, std::memory_order_relaxed);
        pq_capacity = initial_slots + options_.max_points - initial_;
      }
    }
    store_ = std::make_unique<PageStore>(
        std::array<std::string, file_count>{dir + "/graph.pages", dir + "/coordinates.pages", dir + "/pq.pages"},
        std::array<uint64_t, file_count>{pages(options_.max_points, topo_per_page_),
                                         pages(options_.max_points, coord_per_page_), pages(pq_capacity, pq_per_page_)},
        options_.dram, options_.pq_page_bytes, options_.read_only_coordinates, options_.concurrent_query,
        options_.coord_page_bytes);
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query && options_.repack_prealloc_pq) {
      const uint64_t init_pq_pages = pages(initial_, pq_per_page_);
      // Pre-materialize double-buffer PQ extent at startup to avoid first-repack allocation stalls.
      store_->preallocate_backing(File::pq, init_pq_pages * 2 + 1024);
    }
#endif
    IOStats stats;
    Context context(*store_, stats);
    require(options_.pq_cache_percent == 0 || options_.pq_cache_percent == 5 || options_.pq_cache_percent == 20,
            "unsupported PQ cache budget");
    if (options_.pq_cache_percent) {
      const size_t limit = uint64_t(initial_) * 128 * options_.pq_cache_percent / 100 / 132;
      std::ifstream ranking(options_.pq_hot_ids, std::ios::binary);
      require(bool(ranking), "missing tuning PQ access ranking");
      hot_ids_.resize(limit);
      require(bool(ranking.read(reinterpret_cast<char *>(hot_ids_.data()), hot_ids_.size() * sizeof(uint32_t))),
              "short PQ access ranking");
      std::sort(hot_ids_.begin(), hot_ids_.end());
      require(std::adjacent_find(hot_ids_.begin(), hot_ids_.end()) == hot_ids_.end() &&
                  (hot_ids_.empty() || hot_ids_.back() < initial_),
              "invalid PQ access ranking");
      hot_codes_.resize(limit * 128);
      for (size_t i = 0; i < limit; ++i) {
        const auto position = pq_position(hot_ids_[i]);
        const auto page = context.read(File::pq, position / pq_per_page_);
        std::memcpy(hot_codes_.data() + i * 128, page + (position % pq_per_page_) * 128, 128);
      }
    }
    for (auto id : initial_entries) {
      require(!deleted_.test(id), "checkpoint contains a deleted entry");
      const auto &xy = coordinates(id, context);
      entry_frontier_.push_back({id, l2(xy.data(), center1_.data(), d1_), l2(xy.data() + d1_, center2_.data(), d2_)});
    }

    if (options_.acar_angle && !options_.repair_skip_incoming)
      incoming_.resize(options_.max_points);
    if (options_.deferred_backlinks) {
      stale_masks_ =
          std::make_unique<std::atomic<uint64_t> []>(options_.max_points);
      for (uint32_t id = 0; id < options_.max_points; ++id)
        stale_masks_[id].store(0, std::memory_order_relaxed);
      if (!options_.stale_state.empty()) {
        std::ifstream in(options_.stale_state, std::ios::binary);
        require(bool(in) && get<uint32_t>(in) == initial_,
                "invalid stale edge checkpoint");
        for (uint32_t id = 0; id < initial_; ++id) {
          const auto mask = get<uint64_t>(in);
          require(!(mask >> options_.degree), "invalid stale edge mask");
          stale_masks_[id].store(mask, std::memory_order_relaxed);
        }
        require(in.peek() == EOF, "trailing stale edge state");
      }
    }
    // One streaming topology scan; no full adjacency is retained by the index.
    for (uint64_t page = 0; page < pages(initial_, topo_per_page_); ++page) {
      Context scan(*store_, stats);
      for (uint32_t id = page * topo_per_page_; id < std::min<uint64_t>(initial_, (page + 1) * topo_per_page_); ++id)
        for (auto v : neighbors(id, scan)) {
          require(v < initial_, "initial indegree target out of bounds");
          ledger_.add_committed(v);
          if (!incoming_.empty())
            incoming_[v].push_back(id);
        }
    }
#ifdef HVS_CONCURRENT_QUERY
    require(!options_.reclaim_slots || options_.concurrent_query, "reclaim_slots requires concurrent_query");
    if (options_.concurrent_query) {
      require(!options_.pq_sparse, "concurrent_query does not support pq_sparse");
      reclaim_pool_ = std::make_shared<ReclaimPool>();
      auto pos = std::make_shared<std::vector<uint32_t>>(options_.max_points);
      if (pq_positions_.empty()) {
        std::iota(pos->begin(), pos->end(), 0U);
      } else {
        require(pq_positions_.size() == options_.max_points, "pq_positions size mismatch");
        *pos = pq_positions_;
      }
      published_pq_positions_ = std::move(pos);
      store_->init_versions(make_navigation(entry_frontier_, center1_, center2_, published_pq_positions_), initial_);
    }
#else
    require(!options_.reclaim_slots, "reclaim_slots requires HVS_CONCURRENT_QUERY");
#endif
  }
  DualUpdate::~DualUpdate() = default;

  uint64_t DualUpdate::begin_read_cache(File file, unsigned percent, IOStats &preload) {
    return store_->begin_read_cache(file, percent, preload);
  }
  void DualUpdate::end_read_cache() {
    store_->end_read_cache();
  }

  thread_local DualUpdate::Pending *DualUpdate::pending_ = nullptr;
  uint32_t DualUpdate::degree_count(uint32_t id) {
    return pending_ && pending_->owner == this ? pending_->transaction.count(id) : ledger_.count(id);
  }
  DegreeCounters &DualUpdate::transaction_counters() {
    require(pending_ && pending_->owner == this, "missing degree transaction");
    return pending_->counters;
  }
  std::vector<uint32_t> DualUpdate::indegree_snapshot() const {
    // Independent auditing requires quiescent writers, as in G1/checkpoints.
    return ledger_.snapshot(allocated());
  }
  std::vector<uint8_t> DualUpdate::positive_indegree_history() const {
    return ledger_.history(allocated());
  }
  DegreeCounters DualUpdate::degree_counters() const {
    std::lock_guard<std::mutex> lock(degree_stats_mutex_);
    return degree_stats_;
  }
  void DualUpdate::degree_delta(uint32_t id, int delta, DegreeChanges &undo) {
    require(id < allocated() && pending_ && pending_->owner == this, "degree transaction target");
    undo.push_back({id, degree_count(id), ledger_.positive(id)});
    pending_->transaction.change(id, delta);
  }
  void DualUpdate::modify_topology(uint64_t page, const std::function<void(unsigned char *, DegreeChanges &)> &change,
                                   IOStats &stats, bool protect_indegree) {
    for (unsigned attempt = 0;; ++attempt) {
      require(attempt < 1024, "optimistic topology transaction cannot preserve incoming edges");
      static thread_local Page buffer(false);
      auto version = store_->read_for_update(File::topology, page, buffer, stats);
      AtomicDegreeLedger::Transaction transaction(ledger_);
      DegreeCounters counters{};
      DegreeChanges undo;
      Pending pending{ this, transaction, counters, {}, {} };
      auto previous = pending_;
      pending_ = &pending;
      try {
        change(buffer.data(), undo);
      } catch (const DegreeConflict &) {
        pending_ = previous;
        ++stats.optimistic_retries;
        std::this_thread::yield();
        continue;
      } catch (...) {
        pending_ = previous;
        throw;
      }
      pending_ = previous;
      bool complete =
          store_->compare_write(File::topology, page, version, buffer, [&] {
            const auto *diagnosis = options_.insertion_diagnosis;
            return transaction.reserve([&](uint32_t v) {
              return protect_indegree && (!diagnosis || diagnosis->protect_indegree) && !deleted_.test(v);
            });
                                                                       },
                                [&] {
            transaction.commit();
            update_incoming(pending.reverse, stats);
            for (auto[ id, mask ] : pending.refresh)
              stale_masks_[id].store(mask, std::memory_order_relaxed);
#ifdef HVS_PROFILE_PHASES
            ProfileScope wait(stats.detail_profile ? &stats.reverse_lock_ns : nullptr);
#endif
            std::lock_guard<std::mutex> lock(degree_stats_mutex_);
#ifdef HVS_PROFILE_PHASES
            wait.stop();
#endif
#define ADD(field) degree_stats_.field += counters.field
            ADD(reverse_reprunes);
            ADD(full_reprunes);
            ADD(protection_events);
            ADD(protected_edges);
            ADD(protected_old_edges);
            ADD(protected_new_edges);
            ADD(reverse_capacity_conflicts);
            ADD(full_before_edges);
            ADD(full_after_edges);
#undef ADD
            for (unsigned d = 0; d <= 40; ++d) {
              degree_stats_.full_after_degree[d] += counters.full_after_degree[d];
              degree_stats_.full_raw_after_degree[d] += counters.full_raw_after_degree[d];
            }
                                },
                                stats);
      if (complete)
        return;
      ++stats.optimistic_retries;
      std::this_thread::yield();
    }
  }
  std::vector<Edge> DualUpdate::decode(const unsigned char *row) const {
    std::vector<Edge> result;
    decode_into(row, result);
    return result;
  }
  void DualUpdate::decode_into(const unsigned char *row, std::vector<Edge> &result) const {
    uint32_t count;
    std::memcpy(&count, row, 4);
    require(count <= options_.degree, "topology degree corrupt");
    result.resize(count);
    const unsigned stride = options_.edge_distances ? 16 : 8;
    for (auto &edge : result) {
      row += 4;
      std::memcpy(&edge.id, row, 4);
      std::memcpy(edge.ranges.data(), row + 4, 4);
      require(edge.id < allocated() && valid_ranges(edge.ranges), "invalid edge or alpha interval");
      if (options_.edge_distances) {
        std::memcpy(&edge.distance.first, row + 8, 4);
        std::memcpy(&edge.distance.second, row + 12, 4);
        require(std::isfinite(edge.distance.first) && edge.distance.first >= 0 && std::isfinite(edge.distance.second) &&
                    edge.distance.second >= 0,
                "invalid edge distance");
      }
      row += stride - 4;
    }
  }

  void DualUpdate::update_incoming(const std::vector<ReverseChange> &changes, IOStats &stats) {
    if (changes.empty())
      return;
#ifdef HVS_PROFILE_PHASES
    ProfileScope wait(stats.detail_profile ? &stats.reverse_lock_ns : nullptr);
#endif
#ifdef HVS_CONCURRENT_QUERY
    auto *lock_stats = concurrent::tls_lock_stats();
    const uint64_t inc_t0 = lock_stats ? concurrent::steady_now_ns() : 0;
#endif
    std::lock_guard<std::mutex> lock(incoming_mutex_);
#ifdef HVS_CONCURRENT_QUERY
    if (lock_stats) {
      lock_stats->incoming_wait_ns += concurrent::steady_now_ns() - inc_t0;
      ++lock_stats->incoming_calls;
    }
#endif
#ifdef HVS_PROFILE_PHASES
    wait.stop();
#endif
    for (const auto &change : changes) {
      auto &list = incoming_[change.target];
      if (change.add)
        list.push_back(change.source);
      else {
        auto found = std::find(list.begin(), list.end(), change.source);
        require(found != list.end(), "missing reverse adjacency");
        list.erase(found);
      }
    }
  }
  uint64_t DualUpdate::incoming_bytes() const {
    uint64_t size = incoming_.capacity() * sizeof(incoming_[0]);
    for (const auto &row : incoming_)
      size += row.capacity() * sizeof(uint32_t);
    return size;
  }
  void DualUpdate::replace_neighbors(unsigned char *page, uint32_t id, const std::vector<Edge> &replacement,
                                     DegreeChanges &undo) {
    const auto old = decode(page + topology_loc_[id] % topo_per_page_ * record_bytes_);
    auto has = [](const auto &row, uint32_t target) {
      return std::any_of(row.begin(), row.end(), [=](const Edge &edge) { return edge.id == target; });
    };
    if (committed_.test(id)) {
      while (!accounted_.test(id))
        std::this_thread::yield();
      for (const auto &edge : old)
        if (!has(replacement, edge.id)) {
          degree_delta(edge.id, -1, undo);
          if (!incoming_.empty())
            pending_->reverse.push_back({id, edge.id, false});
        }
      for (const auto &edge : replacement)
        if (!has(old, edge.id)) {
          degree_delta(edge.id, 1, undo);
          if (!incoming_.empty())
            pending_->reverse.push_back({id, edge.id, true});
        }
    }
    put_neighbors(page, id, replacement);
  }

  std::vector<Edge> DualUpdate::edges(uint32_t id, Context &context) {
    require(id < allocated(), "topology ID outside allocated range");
    const auto loc = topology_loc_[id];
    return decode(context.read(File::topology, loc / topo_per_page_) + loc % topo_per_page_ * record_bytes_);
  }

  std::vector<uint32_t> DualUpdate::neighbors(uint32_t id, Context &context, float alpha) {
    std::vector<uint32_t> ids;
    for (const auto &edge : edges(id, context))
      if (alpha < 0 || active_at(edge.ranges, alpha))
        ids.push_back(edge.id);
    return ids;
  }
  std::vector<uint32_t> DualUpdate::neighbors(uint32_t id, IOStats &stats) {
    Context context(*store_, stats);
    return neighbors(id, context);
  }
  std::vector<std::vector<uint32_t> >
  DualUpdate::audit_topology(IOStats &stats, uint64_t *stale_edges) {
    const uint32_t n = allocated();
    std::vector<std::vector<uint32_t>> graph(n);
    if (stale_edges)
      *stale_edges = 0;
    for (uint64_t page = 0; page < pages(n, topo_per_page_); ++page) {
      Context context(*store_, stats);
      for (uint32_t id = page * topo_per_page_;
           id < std::min<uint64_t>(n, (page + 1) * topo_per_page_); ++id) {
        if (!committed_.test(id))
          continue;
        const auto row = edges(id, context);
        const auto mask = stale_edges && stale_masks_
                              ? stale_masks_[id].load(std::memory_order_relaxed)
                              : 0;
        require(!(mask >> row.size()),
                "stale edge mask exceeds its topology row");
        graph[id].reserve(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
          graph[id].push_back(row[i].id);
          if ((mask >> i) & 1) {
            require(row[i].ranges == PackedRanges{ 0, 100, 0, 0 },
                    "stale edge interval was overwritten");
            ++*stale_edges;
          }
        }
      }
    }
    return graph;
  }

  void DualUpdate::audit_incoming(const std::vector<std::vector<uint32_t>> &graph) const {
    require(!incoming_.empty() && graph.size() == allocated(), "missing incoming-neighbor table");
    auto checked = std::vector<std::vector<uint32_t>>(incoming_.begin(), incoming_.begin() + graph.size());
    std::vector<size_t> next(graph.size());
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query) {
      for (size_t id = 0; id < checked.size(); ++id)
        std::sort(checked[id].begin(), checked[id].end());
    } else
#endif
    {
#pragma omp parallel for num_threads(options_.update_threads) schedule(static)
      for (size_t id = 0; id < checked.size(); ++id)
        std::sort(checked[id].begin(), checked[id].end());
    }
    for (uint32_t source = 0; source < graph.size(); ++source) {
      for (uint32_t target : graph[source]) {
        require(target < graph.size() && next[target] < checked[target].size() &&
                    checked[target][next[target]] == source, "incoming-neighbor table edge mismatch");
        ++next[target];
      }
    }
    for (size_t id = 0; id < checked.size(); ++id)
      require(next[id] == checked[id].size(), "extra incoming-neighbor table edge");
    for (size_t id = graph.size(); id < incoming_.size(); ++id)
      require(incoming_[id].empty(), "incoming edge targets an unallocated node");
  }

  void DualUpdate::repack_dram_pq() {
    // The replay driver calls this between batches and queries.
    require(options_.dram && !options_.pq_sparse && !options_.pq_cache_percent &&
                !options_.update_cache_mib && !pq_positions_.empty(), "unsupported DRAM PQ repack configuration");
    std::unique_lock<std::shared_mutex> batch(batch_mutex_);
    std::unique_lock<std::shared_mutex> merge(merge_mutex_);
    IOStats ignored;
    const auto graph = audit_topology(ignored);
    std::vector<uint32_t> order;
    order.reserve(graph.size());
    std::vector<uint8_t> seen(graph.size());
    auto visit = [&](uint32_t id) {
      require(id < seen.size(), "invalid BFS ID during PQ repack");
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
    for (uint32_t id = 0; id < graph.size(); ++id) {
      visit(id);
      drain();
    }
    std::vector<uint32_t> source_slots;
    source_slots.reserve(order.size());
    for (uint32_t id : order)
      source_slots.push_back(pq_position(id));
    store_->reorder_dram_pq(source_slots);
    for (uint32_t position = 0; position < order.size(); ++position)
      pq_positions_[order[position]] = position;
  }
  const std::vector<float> &DualUpdate::coordinates(uint32_t id, Context &context) {
#ifdef HVS_PROFILE_PHASES
    ++context.stats.coordinate_calls;
#endif
    require(id < allocated(), "coordinate ID outside allocated range");
    auto saved = context.scratch.vector_index.find(id);
    if (saved != context.scratch.vector_index.end()) {
#ifdef HVS_PROFILE_PHASES
      ++context.stats.coordinate_cache_hits;
#endif
      return context.scratch.vectors[saved->second];
    }
    auto loc = coordinate_loc_[id];
    auto p = context.read(File::coordinates, loc / coord_per_page_) + loc % coord_per_page_ * (d1_ + d2_) * 4;
    auto &xy = context.coordinate_slot(id);
    xy.resize(d1_ + d2_);
    std::memcpy(xy.data(), p, xy.size() * 4);
#ifdef HVS_PROFILE_PHASES
    context.stats.coordinate_materialized_bytes += xy.size() * sizeof(float);
#endif
    return xy;
  }
  std::vector<float> DualUpdate::copy_coordinates_for_audit(uint32_t id, IOStats &stats) {
    Context context(*store_, stats);
    return coordinates(id, context);
  }
  std::vector<uint32_t> DualUpdate::entries() const {
    std::shared_lock<std::shared_mutex> lock(entry_mutex_);
    std::vector<uint32_t> ids;
    for (auto v : entry_frontier_)
      ids.push_back(v.id);
    return ids;
  }
  bool DualUpdate::consolidated(uint32_t id) const {
    require(id < options_.max_points, "consolidated ID bounds");
    return consolidated_[id].load(std::memory_order_acquire);
  }
  size_t DualUpdate::pq_cache_bytes() const {
    return hot_ids_.size() * sizeof(uint32_t) + hot_codes_.size();
  }
  void DualUpdate::export_image(File file, const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    store_->export_image(file, path);
  }
  void DualUpdate::export_pq_positions(const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    require(!pq_positions_.empty(), "PQ map export needs a mapped layout");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(pq_positions_.data()), allocated() * sizeof(uint32_t));
    require(bool(out), "PQ position map export failed");
  }
  void DualUpdate::export_tags(const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    const uint32_t n = allocated();
    std::vector<uint64_t> raw(n);
    for (uint32_t id = 0; id < n; ++id)
      raw[id] = tags_[id].load(std::memory_order_acquire);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(raw.data()), uint64_t(n) * sizeof(uint64_t));
    require(bool(out), "tag export failed");
  }
  void DualUpdate::export_deleted(const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    std::lock_guard<std::mutex> deleting(deletion_mutex_);
    const auto count = marked_count_.load();
    require(count == merged_count_.load(), "checkpoint has unconsolidated deletions");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    put(out, count);
    for (uint32_t id = 0; id < allocated(); ++id)
      if (deleted_.test(id))
        put(out, id);
  }
  void DualUpdate::export_center(const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    require(!center_sum_.empty(), "center export needs live sums");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    put(out, d1_ + d2_);
    put(out, center_count_);
    put(out, uint32_t(has_active_repair_frontier_));
    out.write(reinterpret_cast<const char *>(center_sum_.data()), center_sum_.size() * sizeof(double));
    require(bool(out), "center state export failed");
  }
  void DualUpdate::export_stale(const std::string &path) {
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
    require(bool(stale_masks_), "stale export needs deferred backlinks");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const auto count = allocated();
    put(out, count);
    for (uint32_t id = 0; id < count; ++id)
      put(out, stale_masks_[id].load(std::memory_order_relaxed));
  }
  const uint8_t *DualUpdate::hot_code(uint32_t id) const {
    const auto i = std::lower_bound(hot_ids_.begin(), hot_ids_.end(), id);
    return i != hot_ids_.end() && *i == id ? hot_codes_.data() + (i - hot_ids_.begin()) * 128 : nullptr;
  }
  uint32_t DualUpdate::pq_position(uint32_t id) const {
    return pq_positions_.empty() ? id : pq_positions_[id];
  }
  uint32_t DualUpdate::place_pq(uint32_t id, const std::vector<Edge> &outgoing) {
    if (!outgoing.empty()) {
      const auto page = pq_position(outgoing.front().id) / pq_per_page_;
      if (page < pq_reserved_pages_) {
        auto &mask = pq_occupied_[page];
        auto used = mask.load(std::memory_order_relaxed);
        const auto usable = ~uint64_t(0) >> (64 - pq_per_page_);
        while (const auto free = (~used & usable)) {
          const auto offset = __builtin_ctzll(free);
          const auto updated = used | (uint64_t(1) << offset);
          if (mask.compare_exchange_weak(used, updated, std::memory_order_relaxed))
            return pq_positions_[id] = page * pq_per_page_ + offset;
        }
      }
    }
    return pq_positions_[id] = next_pq_append_.fetch_add(1, std::memory_order_relaxed);
  }
  const uint8_t *DualUpdate::pq_code(uint32_t id, Context &context) {
    if (const auto *code = hot_code(id))
      return code;
    const auto position = pq_position(id);
    const auto offset = (position % pq_per_page_) * 128;
    // Initial codes never change. Insertion into another record on the same
    // physical page still goes through the staged page and its version.
    if (id < initial_) {
      if (const auto *base = store_->resident_pq_page(position / pq_per_page_)) {
        ++context.stats.shared_cache_hits;
        return base + offset;
      }
    }
    return context.read(File::pq, position / pq_per_page_) + offset;
  }
  void DualUpdate::prefetch_pq(const std::vector<uint32_t> &ids, Context &context) {
    auto &pages = context.scratch.pq_pages;
    pages.clear();
    for (auto id : ids) {
      if (hot_code(id))
        continue;
      const auto page = pq_position(id) / pq_per_page_;
      if (id >= initial_ || !store_->resident_pq_page(page))
        pages.push_back(page);
    }
    context.prefetch(File::pq, pages);
  }
  DistancePair DualUpdate::pq_pair(uint32_t a, uint32_t b, Context &context) {
    const auto *left = pq_code(a, context), *right = pq_code(b, context);
    ++context.stats.distance_pairs;
    return pq_l2(pq1_, pq2_, left, right);
  }
  DistancePair DualUpdate::exact_pair(uint32_t a, uint32_t b, Context &context) {
    const auto &x = coordinates(a, context), &y = coordinates(b, context);
    ++context.stats.distance_pairs;
#ifdef __AVX512F__
    if (context.simd_repair)
      return {repair_distance::avx512(x.data(), y.data(), d1_),
              repair_distance::avx512(x.data() + d1_, y.data() + d1_, d2_)};
#endif
    return {l2(x.data(), y.data(), d1_), l2(x.data() + d1_, y.data() + d1_, d2_)};
  }
  float DualUpdate::center_distance(const float *x, const float *center, unsigned dimensions, bool active) const {
#ifdef __AVX512F__
    if (options_.uniform_update_simd)
      return repair_distance::avx512(x, center, dimensions);
#endif
    return active ? active_l2(x, center, dimensions) : l2(x, center, dimensions);
  }
  std::vector<Edge> DualUpdate::select(uint32_t source, std::vector<uint32_t> &ids, bool exact, Context &context,
                                       const std::vector<Edge> &stored, std::ostream *trace, bool reverse_order,
                                       bool force_active, const PairDistance *repair_distance,
                                       PruneCounts *prune_counts) {
    if (!reverse_order) {
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      ids.erase(std::remove(ids.begin(), ids.end(), source), ids.end());
    }
    const unsigned active_angle = force_active ? 10 : options_.acar_angle;
    const bool active_reverse = reverse_order && active_angle;
    const bool cached_source_distances = options_.edge_distances && stored.size() == ids.size();
    if (repair_distance && options_.repair_mixed == 1) {
      prefetch_pq(ids, context);
    } else if (exact && !cached_source_distances) {
      std::vector<uint64_t> pages;
      pages.push_back(coordinate_loc_[source] / coord_per_page_);
      for (auto v : ids)
        pages.push_back(coordinate_loc_[v] / coord_per_page_);
      context.prefetch(File::coordinates, std::move(pages));
      if (repair_distance && options_.repair_mixed == 2)
        prefetch_pq(ids, context);
    } else if (!exact) {
      auto records = ids;
      records.push_back(source);
      prefetch_pq(records, context);
    }
    PairDistance distance = [&](uint32_t a, uint32_t b) {
      if (repair_distance)
        return (*repair_distance)(a, b);
      if (prune_counts) {
        if (a == source || b == source)
          ++context.stats.repair_source_pairs;
        else
          ++context.stats.repair_candidate_pairs;
      }
      if (!exact)
        return pq_pair(a, b, context);
      if (!active_reverse || options_.uniform_update_simd)
        return exact_pair(a, b, context);
      const auto &x = coordinates(a, context), &y = coordinates(b, context);
      ++context.stats.distance_pairs;
      return DistancePair{active_l2(x.data(), y.data(), d1_), active_l2(x.data() + d1_, y.data() + d1_, d2_)};
    };
    std::vector<pipeann::NeighborH> pool;
    for (auto id : ids) {
      const auto cached = std::find_if(stored.begin(), stored.end(), [=](const Edge &e) { return e.id == id; });
      auto d = options_.edge_distances && cached != stored.end() ? cached->distance : distance(source, id);
      pool.emplace_back(id, d.first, d.second, true, 0);
    }
    const auto started = profile_now();
    auto selected = active_reverse
                        ? prune_active_backlinks(std::move(pool), options_.degree, distance, active_angle)
                        : prune_detailed(std::move(pool), options_.degree, distance, options_.acar_angle, prune_counts);
    context.stats.interval_ns += profile_now() - started;
    if (trace) {
      *trace << std::setprecision(9) << source << ' ' << selected.size();
      for (const auto &edge : selected) {
        *trace << ' ' << edge.id_ << ' ' << edge.available_range.size();
        for (auto range : edge.available_range)
          *trace << ' ' << range.first << ' ' << range.second;
      }
      *trace << '\n';
    }
    std::vector<Edge> result;
    for (const auto &v : selected)
      result.push_back({v.id_, merge_two(v.available_range), {v.emb_distance_, v.geo_distance_}});
    return result;
  }

  const std::vector<pipeann::NeighborH> &DualUpdate::insert_candidates(const float *x, const float *y, Context &context,
                                                                       size_t output_count) {
    const auto *diagnosis = options_.insertion_diagnosis;
    const bool exact = diagnosis && diagnosis->exact_candidates;
    auto *profile = context.stats.detail_profile ? &context.stats : nullptr;
    std::optional<DualPQScorer> score;
    if (!exact)
      score.emplace(
          pq1_, pq2_,
          [&](const auto &ids, auto &codes) {
            prefetch_pq(ids, context);
            for (auto id : ids)
              codes.push_back(pq_code(id, context));
            context.stats.distance_pairs += ids.size();
          },
          chunks1_, chunks2_, x, y, context.scratch.scoring, store_->resident_pq_page(0) != nullptr, profile);
    auto &scratch = context.scratch;
    auto &seen = scratch.seen;
    auto &pool = scratch.candidates;
    auto &observed = scratch.observed;
    seen.clear();
    pool.clear();
    observed.clear();
    const bool keep_tail = output_count > options_.L_ins;
    auto add = [&](const std::vector<unsigned> &ids) {
      auto &fresh = scratch.fresh;
      fresh.clear();
      for (auto id : ids)
        if (id < allocated() && committed_.test(id) && seen.insert(id).second)
          fresh.push_back(id);
      if (exact) {
        auto &pages = scratch.candidate_pages;
        pages.clear();
        for (auto id : fresh)
          pages.push_back(coordinate_loc_[id] / coord_per_page_);
        context.prefetch(File::coordinates, std::move(pages));
        for (auto id : fresh) {
          const auto &xy = coordinates(id, context);
          pool.emplace_back(id, l2(x, xy.data(), d1_), l2(y, xy.data() + d1_, d2_), true, 0);
        }
        context.stats.distance_pairs += fresh.size();
      } else {
        const auto &ds = (*score)(fresh);
        for (size_t i = 0; i < fresh.size(); ++i)
          pool.emplace_back(fresh[i], ds[i].first, ds[i].second, true, 0);
      }
      if (keep_tail)
        observed.insert(observed.end(), pool.end() - fresh.size(), pool.end());
    };
    auto &ids = scratch.candidate_ids;
    ids.clear();
    {
      std::shared_lock<std::shared_mutex> lock(entry_mutex_);
      for (const auto &entry : entry_frontier_)
        ids.push_back(entry.id);
    }
    add(ids);
    pareto_rank(pool, scratch.ranked, options_.L_ins, profile);
    for (;;) {
      // Insertion has no query alpha: retain DEG Pareto ranking, but reuse the
      // query engine's beam4 frontier extraction and batched scoring / page I/O.
      auto &frontier = scratch.frontier;
      take_beam(pool, 0, pool.size(), frontier);
      if (frontier.empty())
        break;
      auto &batch = scratch.candidate_pages;
      batch.clear();
      for (auto id : frontier)
        batch.push_back(topology_loc_[id] / topo_per_page_);
      context.prefetch(File::topology, std::move(batch));
      for (auto id : frontier) {
        const auto loc = topology_loc_[id];
        decode_into(context.read(File::topology, loc / topo_per_page_) + loc % topo_per_page_ * record_bytes_,
                    scratch.row);
        ids.clear();
        for (const auto &edge : scratch.row)
          ids.push_back(edge.id);
        add(ids);
      }
      pareto_rank(pool, scratch.ranked, options_.L_ins, profile);
    }
    context.stats.candidate_search_nodes += seen.size();
    if (keep_tail && pool.size() < output_count) {
      // Keep the L=200 traversal unchanged. Extra prune inputs are drawn from
      // scored nodes outside its final frontier without expanding them.
      std::unordered_set<uint32_t> main;
      for (const auto &entry : pool)
        main.insert(entry.id);
      observed.erase(
          std::remove_if(observed.begin(), observed.end(), [&](const auto &entry) { return main.count(entry.id); }),
          observed.end());
      pareto_rank(observed, scratch.ranked, output_count - pool.size(), profile);
      pool.insert(pool.end(), observed.begin(), observed.end());
    }
    return pool;
  }

  uint64_t DualUpdate::probe_candidates(const float *x, const float *y, IOStats &stats) {
    std::shared_lock<std::shared_mutex> lock(batch_mutex_);
    require(!failed_batch_, "candidate probe after failed update");
    Context context(*store_, stats);
    uint64_t hash = 14695981039346656037ULL;
    for (const auto &entry : insert_candidates(x, y, context, options_.C_ins)) {
      hash = (hash ^ entry.id) * 1099511628211ULL;
      for (auto value : {entry.distance1, entry.distance2}) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
      }
    }
    return hash;
  }
  std::vector<QueryResult> DualUpdate::search(const float *x, const float *y, float alpha, unsigned k, unsigned L,
                                              unsigned rerank, QueryWork &work) {
    require(std::isfinite(alpha) && alpha >= 0 && alpha <= 1 && k && L >= k && rerank >= k && rerank <= L,
            "invalid query budget/alpha");
    finite_vector(x, d1_);
    finite_vector(y, d2_);
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query)
      return search_concurrent(x, y, alpha, k, L, rerank, work);
#endif
    std::shared_lock<std::shared_mutex> lock(batch_mutex_);
    require(!failed_batch_, "query after failed update batch");
    Context context(*store_, work.io);
    DualPQScorer score(
        pq1_, pq2_,
        [&](const auto &ids, auto &codes) {
          prefetch_pq(ids, context);
          for (auto id : ids)
            codes.push_back(pq_code(id, context));
          context.stats.distance_pairs += ids.size();
        },
        chunks1_, chunks2_, x, y, context.scratch.scoring, store_->resident_pq_page(0) != nullptr);
    auto pool = query_beam(
        entries(), L,
        [&](const std::vector<unsigned> &ids) {
          if (work.tuning_pq_frequency)
            for (auto id : ids)
              ++work.tuning_pq_frequency->at(id);
          const auto &ds = score(ids);
          std::vector<float> fused;
          fused.reserve(ids.size());
          for (auto d : ds)
            fused.push_back(alpha * d.first + (1 - alpha) * d.second);
          work.pq_evaluations += ids.size();
          return fused;
        },
        [&](const std::vector<unsigned> &ids) {
          std::vector<uint64_t> pages;
          for (auto id : ids)
            pages.push_back(topology_loc_[id] / topo_per_page_);
          context.prefetch(File::topology, std::move(pages));
        },
        [&](unsigned id) { return neighbors(id, context, alpha); },
        [&](unsigned id) { return id < allocated() && committed_.test(id); }, work.expanded);
    std::vector<uint32_t> ids;
    for (const auto &v : pool)
      if (!deleted_.test(v.id) && ids.size() < rerank)
        ids.push_back(v.id);
    // Original Engine reranks in ID order with the upstream SIMD L2 function.
    std::sort(ids.begin(), ids.end());
    std::vector<uint64_t> batch;
    for (auto id : ids)
      batch.push_back(coordinate_loc_[id] / coord_per_page_);
    context.prefetch(File::coordinates, std::move(batch));
    std::vector<QueryResult> result;
    for (auto id : ids) {
      auto loc = coordinate_loc_[id];
      const float *xy = reinterpret_cast<const float *>(context.read(File::coordinates, loc / coord_per_page_) +
                                                        loc % coord_per_page_ * (d1_ + d2_) * 4);
      float a = query_distance_->compare(x, xy, d1_), b = query_distance_->compare(y, xy + d1_, d2_);
      result.push_back(
          {id, tags_[id].load(std::memory_order_acquire), alpha * std::sqrt(std::max(0.f, a)) + (1 - alpha) * std::sqrt(std::max(0.f, b))});
      ++work.exact_evaluations;
    }
    std::sort(result.begin(), result.end(), [](const QueryResult &a, const QueryResult &b) {
      return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    });
    // Linearize final result filtering with delete(tag), including deletions that
    // occurred during rerank. Return length is explicit when fewer than K
    // survive.
    std::lock_guard<std::mutex> guard(deletion_mutex_);
    result.erase(std::remove_if(result.begin(), result.end(),
                                [&](const QueryResult &v) { return deleted_.test(v.id) || !committed_.test(v.id); }),
                 result.end());
    if (result.size() > k)
      result.resize(k);
    return result;
  }

  void DualUpdate::put_neighbors(unsigned char *page, uint32_t id, const std::vector<Edge> &edges) {
    require(edges.size() <= options_.degree, "degree exceeds compact record");
    std::unordered_set<uint32_t> seen;
    auto row = page + topology_loc_[id] % topo_per_page_ * record_bytes_;
    std::memset(row, 0, record_bytes_);
    const auto count = uint32_t(edges.size());
    std::memcpy(row, &count, 4);
    row += 4;
    for (const auto &edge : edges) {
      require(edge.id != id && edge.id < allocated() && seen.insert(edge.id).second && valid_ranges(edge.ranges),
              "self/duplicate/invalid edge");
      std::memcpy(row, &edge.id, 4);
      std::memcpy(row + 4, edge.ranges.data(), 4);
      if (options_.edge_distances) {
        std::memcpy(row + 8, &edge.distance.first, 4);
        std::memcpy(row + 12, &edge.distance.second, 4);
      }
      row += options_.edge_distances ? 16 : 8;
    }
  }
  void DualUpdate::update_entries(uint32_t id, const float *x, const float *y, bool publish,
                                  const std::vector<uint32_t> *outgoing, IOStats &stats) {
    Entry added{id, center_distance(x, center1_.data(), d1_), center_distance(y, center2_.data(), d2_)};
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query && publish && concurrent_hooks_ && concurrent_hooks_->before_point_commit)
      concurrent_hooks_->before_point_commit(id);
#endif
#ifdef HVS_PROFILE_PHASES
    ProfileScope wait(stats.detail_profile ? &stats.entry_lock_ns : nullptr);
#endif
    {
      std::unique_lock<std::shared_mutex> guard(entry_mutex_);
#ifdef HVS_PROFILE_PHASES
      wait.stop();
#endif
      auto candidates = entry_frontier_;
      candidates.erase(
          std::remove_if(candidates.begin(), candidates.end(), [&](const Entry &v) { return deleted_.test(v.id); }),
          candidates.end());
      candidates.push_back(added);
      entry_frontier_ = builder_entry_frontier(std::move(candidates));
      // Publish before releasing the frontier lock, so readers never observe an
      // entry set replaced by a still-uncommitted dominating insertion.
      if (publish) {
        if (!incoming_.empty()) {
          std::vector<ReverseChange> additions;
          for (auto v : *outgoing)
            additions.push_back({id, v, true});
          update_incoming(additions, stats);
        }
#ifdef HVS_CONCURRENT_QUERY
        if (options_.concurrent_query) {
          auto nav = make_navigation(entry_frontier_, center1_, center2_, published_pq_positions_);
          const uint64_t gen = store_->versions()->current_generation();
          const bool ok = store_->versions()->publish_point(
              gen, {}, std::move(nav), id + 1, [&]() noexcept {
                committed_.set(id);
                for (auto v : *outgoing)
                  ledger_.add_committed(v);
                accounted_.set(id);
              });
          require(ok, "publish_point failed during concurrent insert");
        } else
#endif
        {
          committed_.set(id);
          // No throwing work after publication. Counts understate the graph until
          // this short tail finishes; other sources cannot spend an unseen addition.
          for (auto v : *outgoing)
            ledger_.add_committed(v);
          accounted_.set(id);
        }
        if (!center_sum_.empty()) {
          for (unsigned j = 0; j < d1_; ++j)
            center_sum_[j] += x[j];
          for (unsigned j = 0; j < d2_; ++j)
            center_sum_[d1_ + j] += y[j];
          ++center_count_;
        }
      }
    }
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query && publish && concurrent_hooks_ && concurrent_hooks_->after_point_commit)
      concurrent_hooks_->after_point_commit(id);
#endif
  }

  uint32_t DualUpdate::insert(const float *x, const float *y, uint64_t tag, IOStats &stats) {
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query) {
      std::unique_lock<std::shared_mutex> lock(update_mutex_);
      require(!failed_batch_, "insert after failed update batch");
      const auto id = insert_one(x, y, tag, stats);
      if (!center_sum_.empty())
        finish_insert_center(stats);
      return id;
    }
#endif
    if (!center_sum_.empty()) {
      std::unique_lock<std::shared_mutex> lock(batch_mutex_);
      require(!failed_batch_, "insert after failed update batch");
      const auto id = insert_one(x, y, tag, stats);
      finish_insert_center(stats);
      return id;
    }
    std::shared_lock<std::shared_mutex> lock(batch_mutex_);
    require(!failed_batch_, "insert after failed update batch");
    return insert_one(x, y, tag, stats);
  }

  void DualUpdate::insert_batch(const float *x, const float *y, size_t count,
                                uint64_t first_tag, IOStats &stats,
                                unsigned threads,
                                const std::vector<size_t> &order,
                                const std::vector<size_t> &lane_bounds,
                                unsigned refresh_min_stale) {
#ifdef HVS_CONCURRENT_QUERY
    std::unique_lock<std::shared_mutex> lock(options_.concurrent_query ? update_mutex_ : batch_mutex_);
#else
    std::unique_lock<std::shared_mutex> lock(batch_mutex_);
#endif
    require(!failed_batch_, "insert after failed update batch");
    require(threads && (threads == 1 || !options_.insertion_diagnosis),
            "parallel insert does not support diagnostic traces");
    stats.detail_profile = options_.detail_profile;
    require(order.empty() ||
                (order.size() == count && lane_bounds.size() == threads + 1 &&
                 lane_bounds.front() == 0 && lane_bounds.back() == count),
            "invalid clustered insertion assignment");
    if (options_.update_cache_mib && update_caches_.size() < threads) {
      while (update_caches_.size() < threads)
        update_caches_.push_back(std::make_unique<PrivatePageCache>(
            size_t(options_.update_cache_mib) << 20));
    }
    auto load_one = [&](size_t pos, IOStats &worker_stats) {
      const auto i = order.empty() ? pos : order[pos];
      insert_one(x + i * d1_, y + i * d2_, first_tag + i, worker_stats);
    };
    store_->begin_batch();
    try {
      if (threads == 1) {
        stats.insert_threads = 1;
        stats.update_cache =
            update_caches_.empty() ? nullptr : update_caches_[0].get();
        for (size_t i = 0; i < count; ++i)
          load_one(i, stats);
        stats.update_cache = nullptr;
      } else {
        std::vector<IOStats> worker_stats(threads);
        std::vector<std::exception_ptr> errors(threads);
        std::atomic<bool> failed{false};
#ifdef HVS_CONCURRENT_QUERY
        if (options_.concurrent_query) {
          ensure_update_pool(threads);
          auto *parent_lock_stats = concurrent::tls_lock_stats();
          std::vector<concurrent::LockWaitStats> worker_locks(threads);
          stats.insert_threads = threads;
          auto run_wave = [&](size_t wave_begin, size_t wave_end) {
            std::atomic<size_t> next_item{wave_begin};
            std::vector<std::future<void>> futures;
            futures.reserve(threads);
            for (unsigned w = 0; w < threads; ++w) {
              futures.push_back(update_pool_->submit([&, w, wave_end](unsigned) {
                concurrent::LockStatsScope scope(parent_lock_stats ? &worker_locks[w] : nullptr);
                auto &local = worker_stats[w];
                local.detail_profile = options_.detail_profile;
                local.update_cache = update_caches_.empty() ? nullptr : update_caches_[w].get();
                auto one = [&](size_t i) {
                  if (failed.load(std::memory_order_relaxed))
                    return;
                  if (concurrent_hooks_ && concurrent_hooks_->acquire_update_tokens) {
                    if (!concurrent_hooks_->acquire_update_tokens(1.0)) {
                      failed.store(true, std::memory_order_relaxed);
                      return;
                    }
                  }
                  try {
                    load_one(i, local);
                  } catch (...) {
                    errors[w] = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                  }
                };
                if (order.empty()) {
                  for (;;) {
                    const size_t i = next_item.fetch_add(1, std::memory_order_relaxed);
                    if (i >= wave_end || failed.load(std::memory_order_relaxed))
                      break;
                    one(i);
                  }
                } else {
                  for (size_t i = lane_bounds[w]; i < lane_bounds[w + 1]; ++i)
                    one(i);
                }
              }));
            }
            for (auto &f : futures)
              f.get();
          };
          const size_t split = (concurrent_hooks_ && order.empty() && concurrent_hooks_->insert_wave_split > 0 &&
                                concurrent_hooks_->insert_wave_split < count)
                                   ? concurrent_hooks_->insert_wave_split
                                   : 0;
          if (split > 0) {
            run_wave(0, split);
            if (!failed.load(std::memory_order_relaxed) && concurrent_hooks_->on_insert_wave_done)
              concurrent_hooks_->on_insert_wave_done(split);
            run_wave(split, count);
          } else {
            run_wave(0, count);
          }
          for (const auto &error : errors)
            if (error)
              std::rethrow_exception(error);
          for (const auto &worker : worker_stats)
            stats.add_insert_worker(worker);
          if (parent_lock_stats)
            for (const auto &wl : worker_locks)
              parent_lock_stats->add(wl);
        } else
#endif
        {
#pragma omp parallel num_threads(threads)
          {
            const unsigned worker = omp_get_thread_num();
            auto &local = worker_stats[worker];
            local.detail_profile = options_.detail_profile;
            local.update_cache =
                update_caches_.empty() ? nullptr : update_caches_[worker].get();
#pragma omp single
            stats.insert_threads = omp_get_num_threads();
            auto one = [&](size_t i) {
              if (failed.load(std::memory_order_relaxed))
                return;
              try {
                load_one(i, local);
              } catch (...) {
                errors[worker] = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            };
            if (order.empty()) {
#pragma omp for schedule(dynamic, 1)
              for (size_t i = 0; i < count; ++i)
                one(i);
            } else {
              for (size_t i = lane_bounds[worker]; i < lane_bounds[worker + 1]; ++i)
                one(i);
            }
          }
          require(stats.insert_threads == threads, "OpenMP did not start the requested update team");
          for (const auto &error : errors)
            if (error)
              std::rethrow_exception(error);
          for (const auto &worker : worker_stats)
            stats.add_insert_worker(worker);
        }
      }
      if (options_.deferred_backlinks >= 2 || refresh_min_stale)
        refresh_backlinks(stats, threads, refresh_min_stale ? refresh_min_stale : 1, options_.acar_angle != 0);
#ifdef HVS_PROFILE_PHASES
      const auto flush_begin = profile_now();
#endif
      store_->flush_batch(stats, options_.insert_batch_writes);
#ifdef HVS_PROFILE_PHASES
      stats.insert_flush_ns += profile_now() - flush_begin;
#endif
      if (!center_sum_.empty())
        finish_insert_center(stats);
    } catch (...) {
      failed_batch_ = true;
      throw;
    }
    stats.cache_bytes = pq_cache_bytes();
    stats.reverse_graph_bytes = incoming_bytes();
}
void DualUpdate::refresh_intervals(IOStats &stats, unsigned threads, unsigned min_stale) {
#ifdef HVS_CONCURRENT_QUERY
  std::unique_lock<std::shared_mutex> lock(options_.concurrent_query ? update_mutex_ : batch_mutex_);
#else
  std::unique_lock<std::shared_mutex> lock(batch_mutex_);
#endif
  require(!failed_batch_ && options_.deferred_backlinks == 1 && threads && min_stale && min_stale <= options_.degree,
          "explicit refresh requires a healthy deferred-backlink index");
  const bool chunked = options_.refresh_chunk_groups > 0;
  if (!chunked)
    store_->begin_batch();
  try {
    refresh_backlinks(stats, threads, min_stale, options_.acar_angle != 0, chunked);
    if (!chunked)
      store_->flush_batch(stats, options_.insert_batch_writes);
  } catch (...) {
    failed_batch_ = true;
    throw;
  }
}
void DualUpdate::refresh_backlinks(IOStats &stats, unsigned threads,
                                   unsigned min_stale, bool force_active, bool chunked_batch) {
  const auto start = profile_now();
  const unsigned eff_threads =
      (options_.refresh_max_threads > 0 && options_.refresh_max_threads < threads)
          ? options_.refresh_max_threads
          : threads;
  std::vector<std::pair<uint64_t, std::vector<uint32_t> > > groups;
  for (uint32_t id = 0; id < allocated(); ++id) {
    if (unsigned(__builtin_popcountll(
            stale_masks_[id].load(std::memory_order_relaxed))) < min_stale ||
        deleted_.test(id))
      continue;
    const auto page = topology_loc_[id] / topo_per_page_;
    if (groups.empty() || groups.back().first != page)
      groups.emplace_back(page, std::vector<uint32_t>{});
    groups.back().second.push_back(id);
    ++stats.backlink_refresh_rows;
  }
  std::vector<IOStats> per_worker(eff_threads);
  std::vector<std::exception_ptr> errors(eff_threads);
  std::atomic<bool> failed{ false };
  const auto coordinate_file = static_cast<unsigned>(File::coordinates);
  auto ids = [](const auto &row) {
    std::vector<uint32_t> result;
    result.reserve(row.size());
    for (const auto &edge : row)
      result.push_back(edge.id);
    return result;
  };
  auto run_refresh_group = [&](size_t i, unsigned worker, IOStats &local) {
    if (failed.load(std::memory_order_relaxed))
      return;
    try {
      const auto &group = groups[i];
      modify_topology(group.first,
                      [&](unsigned char *page, DegreeChanges &undo) {
            for (auto id : group.second) {
              Context context(*store_, local);
              context.simd_repair = options_.insert_simd_exact;
              const auto old = decode(
                  page + topology_loc_[id] % topo_per_page_ * record_bytes_);
              const auto old_ids = ids(old);
              auto candidates = old_ids;
              if (options_.deferred_backlinks == 3 &&
                  candidates.size() > 40) {
                std::vector<pipeann::NeighborH> distances;
                for (auto v : candidates) {
                  const auto d = pq_pair(id, v, context);
                  distances.emplace_back(v, d.first, d.second, true, 0);
                }
                const auto ranked = pareto_order(std::move(distances), 40);
                candidates.clear();
                for (const auto &v : ranked)
                  candidates.push_back(v.id);
                ++local.backlink_refresh_prefilter_rows;
              }
              auto ranked = select(id, candidates, true, context, old,
                                   nullptr, true, force_active);
              const auto guarded = protect_last_incoming(
                  old_ids, ids(ranked), options_.degree,
                  [&](uint32_t v) { return degree_count(v); },
                  [&](uint32_t v) { return !deleted_.test(v); });
              std::vector<Edge> row;
              row.reserve(guarded.ids.size());
              const auto old_mask =
                  stale_masks_[id].load(std::memory_order_relaxed);
              uint64_t stale = 0;
              for (auto v : guarded.ids) {
                const auto found =
                    std::find_if(ranked.begin(), ranked.end(),
                                 [=](const Edge &e) { return e.id == v; });
                if (found != ranked.end()) {
                  row.push_back(*found);
                } else {
                  const auto previous =
                      std::find(old_ids.begin(), old_ids.end(), v) -
                      old_ids.begin();
                  require(
                      size_t(previous) < old.size(),
                      "protected refresh edge is absent from its old row");
                  stale |= ((old_mask >> previous) & 1) << row.size();
                  row.push_back(old[previous]);
                }
              }
              replace_neighbors(page, id, row, undo);
              pending_->refresh.emplace_back(id, stale);
            }
                      },
                      local);
    }
    catch (...) {
      errors[worker] = std::current_exception();
      failed.store(true, std::memory_order_relaxed);
    }
  };
#ifdef HVS_CONCURRENT_QUERY
  if (options_.concurrent_query) {
    ensure_update_pool(eff_threads);
    auto *parent_lock_stats = concurrent::tls_lock_stats();
    std::vector<concurrent::LockWaitStats> worker_locks(eff_threads);
    const size_t chunk_sz =
        (chunked_batch && options_.refresh_chunk_groups > 0) ? size_t(options_.refresh_chunk_groups) : groups.size();
    const auto pace_t0 = std::chrono::steady_clock::now();
    uint64_t rows_done = 0;
    for (size_t c_begin = 0; c_begin < groups.size(); c_begin += std::max<size_t>(1, chunk_sz)) {
      const size_t c_end = std::min(groups.size(), c_begin + std::max<size_t>(1, chunk_sz));
      if (chunked_batch)
        store_->begin_batch();
      const size_t c_len = c_end - c_begin;
      std::vector<std::future<void>> futures;
      futures.reserve(eff_threads);
      for (unsigned w = 0; w < eff_threads; ++w) {
        futures.push_back(update_pool_->submit([&, w, c_begin, c_len](unsigned) {
          concurrent::LockStatsScope scope(parent_lock_stats ? &worker_locks[w] : nullptr);
          auto &local = per_worker[w];
          local.detail_profile = options_.detail_profile;
          local.update_cache = update_caches_.empty() ? nullptr : update_caches_[w].get();
          const size_t begin = c_begin + c_len * w / eff_threads;
          const size_t end = c_begin + c_len * (w + 1) / eff_threads;
          for (size_t i = begin; i < end; ++i)
            run_refresh_group(i, w, local);
        }));
      }
      for (auto &f : futures)
        f.get();
      for (const auto &error : errors)
        if (error)
          std::rethrow_exception(error);
      if (chunked_batch)
        store_->flush_batch(stats, options_.insert_batch_writes);
      if (options_.refresh_rate_rows_per_s > 0.0) {
        for (size_t i = c_begin; i < c_end; ++i)
          rows_done += groups[i].second.size();
        const double target_s = double(rows_done) / options_.refresh_rate_rows_per_s;
        const auto target_tp = pace_t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                             std::chrono::duration<double>(target_s));
        const auto now_tp = std::chrono::steady_clock::now();
        if (target_tp > now_tp)
          std::this_thread::sleep_until(target_tp);
      }
    }
    if (parent_lock_stats)
      for (const auto &wl : worker_locks)
        parent_lock_stats->add(wl);
  } else
#endif
  {
#pragma omp parallel num_threads(eff_threads)
    {
      const unsigned worker = omp_get_thread_num();
      auto &local = per_worker[worker];
      local.detail_profile = options_.detail_profile;
      local.update_cache =
          update_caches_.empty() ? nullptr : update_caches_[worker].get();
#pragma omp for schedule(static)
      for (size_t i = 0; i < groups.size(); ++i)
        run_refresh_group(i, worker, local);
    }
  }
  for (const auto &error : errors)
    if (error)
      std::rethrow_exception(error);
  for (const auto &worker : per_worker) {
    stats.add_insert_worker(worker);
    stats.backlink_refresh_coordinates += worker.read_pages[coordinate_file];
    stats.backlink_refresh_prefilter_rows +=
        worker.backlink_refresh_prefilter_rows;
  }
  stats.backlink_refresh_ns += profile_now() - start;
  }
  uint32_t DualUpdate::insert_one(const float *x, const float *y, uint64_t tag, IOStats &stats) {
#ifdef HVS_PROFILE_PHASES
    auto insert_start = profile_now(), phase_start = insert_start;
    ProfileFinish finish{stats, insert_start, phase_start};
    auto phase = [&](unsigned i) {
      auto now = profile_now();
      stats.phase_ns[i] += now - phase_start;
      phase_start = now;
    };
#endif
    finite_vector(x, d1_);
    finite_vector(y, d2_);
    std::shared_lock<std::shared_mutex> merging(merge_mutex_);
    uint32_t id;
    {
#ifdef HVS_PROFILE_PHASES
      ProfileScope wait(stats.detail_profile ? &stats.append_lock_ns : nullptr);
#endif
      std::lock_guard<std::mutex> guard(tag_mutex_);
#ifdef HVS_PROFILE_PHASES
      wait.stop();
#endif
      require(tag_to_id_.find(tag) == tag_to_id_.end(), "tag already allocated");
      bool reused = false;
#ifdef HVS_CONCURRENT_QUERY
      if (options_.reclaim_slots && options_.concurrent_query && reclaim_pool_) {
        std::lock_guard<std::mutex> rlock(reclaim_pool_->mutex);
        if (!reclaim_pool_->free_ids.empty()) {
          id = reclaim_pool_->free_ids.front();
          reclaim_pool_->free_ids.pop_front();
          reused = true;
        }
      }
#endif
      if (reused) {
        const uint64_t old_tag = tags_[id].load(std::memory_order_acquire);
        auto old_it = tag_to_id_.find(old_tag);
        if (old_it != tag_to_id_.end() && old_it->second == id)
          tag_to_id_.erase(old_it);
        {
          std::lock_guard<std::mutex> dguard(deletion_mutex_);
          committed_.clear(id);
          accounted_.clear(id);
          deleted_.clear(id);
          consolidated_[id].store(false, std::memory_order_release);
          ledger_.reset_reclaimed(id);
        }
        tags_[id].store(tag, std::memory_order_release);
        tag_to_id_.emplace(tag, id);
#ifdef HVS_CONCURRENT_QUERY
        reclaim_pool_->total_reused.fetch_add(1, std::memory_order_relaxed);
#endif
      } else {
        id = next_id_.load(std::memory_order_relaxed);
        require(id < options_.max_points, "max-points exhausted");
        tags_[id].store(tag, std::memory_order_release);
        tag_to_id_.emplace(tag, id);
        next_id_.store(id + 1, std::memory_order_release);
      }
    }
    // A failed insert consumes its ID and remains uncommitted. No old ID or
    // physical slot is recycled, including after consolidation.
    Context context(*store_, stats);
    context.simd_repair = options_.insert_simd_exact;
    auto loc = coordinate_loc_[id];
    store_->modify(
        File::coordinates, loc / coord_per_page_,
        [&](unsigned char *page) {
          auto p = page + loc % coord_per_page_ * (d1_ + d2_) * 4;
          std::memcpy(p, x, d1_ * 4);
          std::memcpy(p + d1_ * 4, y, d2_ * 4);
        },
        stats);
    auto write_pq = [&](uint32_t position) {
      store_->modify(
          File::pq, position / pq_per_page_,
          [&](unsigned char *page) {
            auto *code = page + (position % pq_per_page_) * 128;
            pq1_.deflate_vec(x, code);
            pq2_.deflate_vec(y, code + 64);
          },
          stats);
    };
    if (!options_.pq_sparse)
      write_pq(pq_position(id));
#ifdef HVS_PROFILE_PHASES
    phase(0);
#endif
    const auto *diagnosis = options_.insertion_diagnosis;
    const bool protecting = !diagnosis || diagnosis->protect_indegree;
    const bool original_reverse = diagnosis && bool(diagnosis->original_reverse_prune);
    const bool native_reverse = !diagnosis || !diagnosis->previous_reverse;
    const std::vector<uint32_t> *original = diagnosis && !diagnosis->original_candidates.empty()
                                                ? &diagnosis->original_candidates.at(id - initial_)
                                                : nullptr;
    const size_t candidate_limit = original ? original->size() : options_.C_ins;
    auto &ids = context.scratch.selected_ids;
    ids.clear();
    if (original && diagnosis->replay_original_candidates) {
      ids = *original;
    } else {
      const auto coord = static_cast<unsigned>(File::coordinates);
      const auto reads = stats.read_pages[coord], overlay = stats.overlay_reads[coord];
      const auto &candidates = insert_candidates(x, y, context, candidate_limit);
      for (const auto &v : candidates)
        if (!deleted_.test(v.id) && ids.size() < candidate_limit)
          ids.push_back(v.id);
      stats.candidate_search_coordinate_reads += stats.read_pages[coord] - reads;
      stats.candidate_search_coordinate_overlay += stats.overlay_reads[coord] - overlay;
    }
    if (original)
      require(ids.size() == candidate_limit, "candidate trace count cannot be replayed");
    stats.candidate_inputs += ids.size();
#ifdef HVS_PROFILE_PHASES
    phase(1);
#endif
    auto selected = select(id, ids, true, context, {}, diagnosis ? diagnosis->new_edge_trace : nullptr);
#ifdef HVS_PROFILE_PHASES
    phase(2);
#endif
    if (options_.pq_sparse) {
      const auto position = place_pq(id, selected);
      if (position / pq_per_page_ < pq_reserved_pages_)
        ++stats.pq_hole_inserts;
      else
        ++stats.pq_append_inserts;
      write_pq(position);
    }
    modify_topology(
        topology_loc_[id] / topo_per_page_,
        [&](unsigned char *page, DegreeChanges &undo) { replace_neighbors(page, id, selected, undo); }, stats);

#ifdef HVS_PROFILE_PHASES
    phase(3);
#endif
    std::vector<std::pair<uint64_t, std::vector<uint32_t>>> groups;
    if (original_reverse || native_reverse) {
      for (const auto &edge : selected)
        groups.emplace_back(topology_loc_[edge.id] / topo_per_page_, std::vector<uint32_t>{edge.id});
    } else {
      std::map<uint64_t, std::vector<uint32_t>> by_page;
      for (const auto &edge : selected)
        by_page[topology_loc_[edge.id] / topo_per_page_].push_back(edge.id);
      groups.assign(by_page.begin(), by_page.end());
    }
    for (const auto &group : groups) {
      modify_topology(group.first,
                      [&](unsigned char *page, DegreeChanges &undo) {
            for (auto target : group.second) {
              while (committed_.test(target) && !accounted_.test(target))
                std::this_thread::yield();
              auto p = page + topology_loc_[target] % topo_per_page_ * record_bytes_;
              auto old = decode(p);
              auto ids = [](const auto &row) {
                std::vector<uint32_t> out;
                for (const auto &edge : row)
                  out.push_back(edge.id);
                return out;
              };
              auto candidates = ids(old);
              if (std::find(candidates.begin(), candidates.end(), id) != candidates.end())
                continue;
              const auto forward =
                  std::find_if(selected.begin(), selected.end(), [&](const auto &edge) { return edge.id == target; });
              Edge backlink{id, forward->ranges, forward->distance};
              candidates.push_back(id);
              const auto n = old.size();
              if (options_.deferred_backlinks && n < options_.degree) {
                backlink.ranges = { 0, 100, 0, 0 };
                old.push_back(backlink);
                replace_neighbors(page, target, old, undo);
                const auto old_mask =
                    stale_masks_[target].load(std::memory_order_relaxed);
                pending_->refresh.emplace_back(target,
                                               old_mask | (uint64_t(1) << n));
                continue;
              }
              if (original_reverse || native_reverse || options_.acar_angle || n == options_.degree) {
#ifdef HVS_PROFILE_PHASES
                auto reprune_tick = profile_now();
#endif
                auto stored = old;
                stored.push_back(backlink);
                std::vector<Edge> ranked;
                std::array<uint64_t, file_count> reads, overlays;
                std::copy_n(stats.read_pages, file_count, reads.begin());
                std::copy_n(stats.overlay_reads, file_count, overlays.begin());
                if (original_reverse) {
                  std::rotate(candidates.begin(), candidates.end() - 1, candidates.end());
                  ranked = diagnosis->original_reverse_prune(target, candidates);
                  require(ranked.size() <= options_.degree, "original reverse result exceeds degree");
                } else {
                  if (native_reverse)
                    std::rotate(candidates.begin(), candidates.end() - 1, candidates.end());
                  ranked = select(target, candidates, options_.exact_reprune, context, stored, nullptr,
                                  native_reverse);
                }
                ++stats.backlink_prune_calls;
                for (unsigned f = 0; f < file_count; ++f) {
                  stats.backlink_read_pages[f] += stats.read_pages[f] - reads[f];
                  stats.backlink_overlay_reads[f] += stats.overlay_reads[f] - overlays[f];
                }
#ifdef HVS_PROFILE_PHASES
                stats.reprune_ns += profile_now() - reprune_tick;
#endif
                unsigned raw_degree = ranked.size();
                auto protected_row = protecting ? protect_last_incoming(
                                                      ids(old), ids(ranked), options_.degree,
                                                      [&](uint32_t v) { return degree_count(v); },
                                                      [&](uint32_t v) { return !deleted_.test(v); }, id)
                                                : ProtectedNeighbors{ids(ranked)};
                ++transaction_counters().reverse_reprunes;
                auto restored = protected_row.old_restored + protected_row.new_restored;
                transaction_counters().protection_events += restored > 0;
                transaction_counters().protected_edges += restored;
                transaction_counters().protected_old_edges += protected_row.old_restored;
                transaction_counters().protected_new_edges += protected_row.new_restored;
                transaction_counters().reverse_capacity_conflicts += protected_row.capacity_conflict;
                if (n == options_.degree) {
                  ++transaction_counters().full_reprunes;
                  transaction_counters().full_before_edges += n;
                  transaction_counters().full_after_edges += protected_row.ids.size();
                  ++transaction_counters().full_after_degree[protected_row.ids.size()];
                  ++transaction_counters().full_raw_after_degree[raw_degree];
                }
                std::vector<Edge> final;
                const auto old_mask =
                    stale_masks_
                        ? stale_masks_[target].load(std::memory_order_relaxed)
                        : 0;
                uint64_t stale = 0;
                for (auto v : protected_row.ids) {
                  auto found = std::find_if(ranked.begin(), ranked.end(), [=](const Edge &e) { return e.id == v; });
                  if (found != ranked.end())
                    final.push_back(*found);
                  else {
                    auto keep = std::find_if(stored.begin(), stored.end(), [=](const Edge &e) { return e.id == v; });
                    require(keep != stored.end(), "protected edge is absent from the input row");
                    stale |= ((old_mask >> (keep - stored.begin())) & 1)
                             << final.size();
                    final.push_back(*keep);
                  }
                }
                replace_neighbors(page, target, final, undo);
                if (stale_masks_)
                  pending_->refresh.emplace_back(target, stale);
              } else {
                old.push_back(backlink);
                replace_neighbors(page, target, old, undo);
              }
            }
                      },
                      stats);
    }
#ifdef HVS_PROFILE_PHASES
    phase(4);
#endif
    require(!protecting || ledger_.count(id) > 0,
            "insert cannot commit: no incoming edge after "
            "protected reverse insertion");
    std::vector<uint32_t> outgoing;
    for (const auto &edge : selected)
      outgoing.push_back(edge.id);
    update_entries(id, x, y, true, &outgoing, stats);
#ifdef HVS_PROFILE_PHASES
    phase(5);
#endif
    return id;
  }

  bool DualUpdate::erase(uint64_t tag) {
    uint32_t id;
    {
      std::lock_guard<std::mutex> guard(tag_mutex_);
      auto found = tag_to_id_.find(tag);
      if (found == tag_to_id_.end())
        return false;
      id = found->second;
    }
#ifdef HVS_CONCURRENT_QUERY
    auto *lock_stats = concurrent::tls_lock_stats();
    const uint64_t del_t0 = lock_stats ? concurrent::steady_now_ns() : 0;
#endif
    std::lock_guard<std::mutex> guard(deletion_mutex_);
#ifdef HVS_CONCURRENT_QUERY
    if (lock_stats) {
      lock_stats->deletion_wait_ns += concurrent::steady_now_ns() - del_t0;
      ++lock_stats->deletion_calls;
    }
#endif
    if (!committed_.test(id) || deleted_.test(id))
      return false;
    deleted_.set(id);
    marked_count_.fetch_add(1, std::memory_order_release);
    return true;
  }
  bool DualUpdate::consolidation_due() const {
    auto marked = marked_count_.load(std::memory_order_acquire);
    auto merged = merged_count_.load(std::memory_order_acquire);
    uint32_t live = allocated() - marked;
    return double(marked - merged) >= std::max(1., double(live) * options_.consolidate_ratio);
  }
  void DualUpdate::set_center(const std::function<bool(uint32_t)> &dead, IOStats &stats) {
    require(center_count_, "entry center requires a live point");
#ifdef HVS_PROFILE_PHASES
    const auto start = profile_now();
    const auto file = static_cast<unsigned>(File::coordinates);
    const auto read_before = stats.read_pages[file], io_before = stats.read_io_ns[file];
#endif
    const auto *sums = &center_sum_;
    std::vector<double> scanned;
    if (options_.scan_live_center && dead) {
      scanned.resize(center_sum_.size());
      uint32_t count = 0;
      for (uint32_t id = 0; id < allocated();) {
        Context context(*store_, stats);
        const auto end = std::min<uint64_t>(allocated(), uint64_t(id) + coord_per_page_);
        for (; id < end; ++id) {
          if (!committed_.test(id) || dead(id))
            continue;
          const auto &xy = coordinates(id, context);
          for (size_t j = 0; j < xy.size(); ++j)
            scanned[j] += xy[j];
          ++count;
        }
      }
      require(count == center_count_, "scanned live count does not match incremental count");
      sums = &scanned;
    }
    for (unsigned j = 0; j < d1_; ++j)
      center1_[j] = float((*sums)[j] / center_count_);
    for (unsigned j = 0; j < d2_; ++j)
      center2_[j] = float((*sums)[d1_ + j] / center_count_);
#ifdef HVS_PROFILE_PHASES
    stats.entry_mean_ns += profile_now() - start;
    stats.entry_mean_pages += stats.read_pages[file] - read_before;
    stats.entry_mean_io_ns += stats.read_io_ns[file] - io_before;
#endif
  }
  void DualUpdate::finish_insert_center(IOStats &stats) {
#ifdef HVS_PROFILE_PHASES
    const auto start = profile_now();
#endif
    // Keep a common entry-scoring center during the parallel batch. Refresh
    // the published frontier once all its insertions are visible.
    set_center([&](uint32_t id) { return consolidated(id); }, stats);
    rescore_live_entries(stats);
#ifdef HVS_PROFILE_PHASES
    stats.insert_center_ns += profile_now() - start;
#endif
  }
  void DualUpdate::rescore_live_entries(IOStats &stats) {
    const auto ids = entries();
    std::vector<Entry> frontier;
    Context context(*store_, stats);
    for (auto id : ids) {
      if (deleted_.test(id))
        continue;
      const auto &xy = coordinates(id, context);
      frontier.push_back({id, center_distance(xy.data(), center1_.data(), d1_),
                          center_distance(xy.data() + d1_, center2_.data(), d2_)});
    }
    if (!frontier.empty()) {
      std::unique_lock<std::shared_mutex> guard(entry_mutex_);
      entry_frontier_ = builder_entry_frontier(std::move(frontier));
#ifdef HVS_CONCURRENT_QUERY
      if (options_.concurrent_query) {
        auto nav = make_navigation(entry_frontier_, center1_, center2_, published_pq_positions_);
        const uint64_t gen = store_->versions()->current_generation();
        require(store_->versions()->publish_point(gen, {}, std::move(nav), allocated(), []() noexcept {}),
                "rescore_live_entries navigation publish failed");
      }
#endif
    }
  }
  void DualUpdate::rebuild_entries(IOStats &stats) {
    Context context(*store_, stats);
    rebuild_entries(context);
  }
  void DualUpdate::rebuild_entries(Context &context) {
    std::vector<Entry> replacement;
    for (uint32_t id = 0; id < allocated(); ++id) {
      if (!committed_.test(id) || deleted_.test(id))
        continue;
      const auto &xy = coordinates(id, context);
      Entry added{id, center_distance(xy.data(), center1_.data(), d1_),
                  center_distance(xy.data() + d1_, center2_.data(), d2_)};
      replacement.push_back(added);
      replacement = builder_entry_frontier(std::move(replacement));
      // A scan must not turn coordinates or topology into a persistent RAM index.
      if (id % coord_per_page_ == coord_per_page_ - 1) {
        context.reset_coordinates();
      }
    }
    std::unique_lock<std::shared_mutex> guard(entry_mutex_);
    entry_frontier_.swap(replacement);
  }
  void DualUpdate::refresh_repair_entries(const std::map<uint64_t, std::vector<uint32_t>> &affected,
                                          const std::function<bool(uint32_t)> &dead, IOStats &stats,
                                          const std::vector<Entry> *repaired) {
    std::vector<Entry> frontier;
    {
      std::shared_lock<std::shared_mutex> guard(entry_mutex_);
      for (const auto &entry : entry_frontier_)
        if (!dead(entry.id))
          frontier.push_back(entry);
    }
    if (!center_sum_.empty()) {
      if (!affected.empty() && !has_active_repair_frontier_)
        frontier.clear();
#ifdef HVS_PROFILE_PHASES
      const auto score_begin = profile_now();
#endif
      const auto file = static_cast<unsigned>(File::coordinates);
      const auto before = stats.read_pages[file];
      auto score = [&](uint32_t id, Context &context) {
        const auto &xy = coordinates(id, context);
        ++stats.entry_score_vectors;
        return Entry{id, center_distance(xy.data(), center1_.data(), d1_, true),
                     center_distance(xy.data() + d1_, center2_.data(), d2_, true)};
      };
      {
        Context context(*store_, stats);
        for (auto &entry : frontier)
          entry = score(entry.id, context);
      }
      if (repaired) {
        frontier.insert(frontier.end(), repaired->begin(), repaired->end());
        stats.entry_score_reused += repaired->size();
      } else {
        for (const auto &group : affected) {
          Context context(*store_, stats);
          for (auto id : group.second)
            frontier.push_back(score(id, context));
        }
      }
      stats.entry_score_pages += stats.read_pages[file] - before;
#ifdef HVS_PROFILE_PHASES
      const auto frontier_begin = profile_now();
      stats.entry_score_ns += frontier_begin - score_begin;
#endif
      frontier = builder_entry_frontier(std::move(frontier));
#ifdef HVS_PROFILE_PHASES
      stats.entry_frontier_ns += profile_now() - frontier_begin;
#endif
      has_active_repair_frontier_ |= !affected.empty();
      if (frontier.empty()) {
        Context context(*store_, stats);
        rebuild_entries(context);
        return;
      }
      std::unique_lock<std::shared_mutex> guard(entry_mutex_);
      entry_frontier_.swap(frontier);
      return;
    }
    if (!affected.empty()) {
      // The original CA-PFR recomputes both centers over the allocated vector
      // prefix. Repair then contributes its sources to the update frontier.
      // The loaded base entrances predate that frontier's first repair.
      if (!has_active_repair_frontier_)
        frontier.clear();
      const uint32_t n = allocated();
      const size_t dimension = d1_ + d2_;
#ifdef HVS_PROFILE_PHASES
      const auto file = static_cast<unsigned>(File::coordinates);
      const auto mean_begin = profile_now(), pages_before = stats.read_pages[file], io_before = stats.read_io_ns[file];
#endif
      std::vector<float> center(dimension, 0.f);
      for (uint32_t id = 0; id < n;) {
        Context context(*store_, stats);
        const uint32_t end = std::min<uint64_t>(n, uint64_t(id) + coord_per_page_);
        while (id < end) {
          const auto &xy = coordinates(id++, context);
          for (size_t j = 0; j < dimension; ++j)
            center[j] += xy[j];
        }
      }
      for (auto &value : center)
        value /= n;
#ifdef HVS_PROFILE_PHASES
      const auto score_begin = profile_now();
      stats.entry_mean_ns += score_begin - mean_begin;
      stats.entry_mean_pages += stats.read_pages[file] - pages_before;
      stats.entry_mean_io_ns += stats.read_io_ns[file] - io_before;
#endif
      for (const auto &group : affected) {
        Context context(*store_, stats);
        for (auto id : group.second) {
          const auto &xy = coordinates(id, context);
          frontier.push_back(
              {id, active_l2(xy.data(), center.data(), d1_), active_l2(xy.data() + d1_, center.data() + d1_, d2_)});
        }
      }
#ifdef HVS_PROFILE_PHASES
      const auto frontier_begin = profile_now();
      stats.entry_score_ns += frontier_begin - score_begin;
#endif
      frontier = builder_entry_frontier(std::move(frontier));
#ifdef HVS_PROFILE_PHASES
      stats.entry_frontier_ns += profile_now() - frontier_begin;
#endif
      has_active_repair_frontier_ = true;
    }
    if (frontier.empty()) {
      Context context(*store_, stats);
      rebuild_entries(context);
      return;
    }
    std::unique_lock<std::shared_mutex> guard(entry_mutex_);
    entry_frontier_.swap(frontier);
  }
  void DualUpdate::write_delete_plans(const DeletePlans &plans, IOStats &stats) {
    const auto *diagnosis = options_.insertion_diagnosis;
    const bool protect = !options_.report_delete_indegree && (!diagnosis || diagnosis->protect_indegree);
    auto apply = [&](const auto &rows, unsigned char *buffer, DegreeChanges &undo) {
      for (const auto &plan : rows) {
        replace_neighbors(buffer, plan.first, plan.second, undo);
        if (stale_masks_)
          pending_->refresh.emplace_back(plan.first, 0);
      }
    };
    auto write_one = [&](const auto &plan) {
      modify_topology(
          plan.first, [&](unsigned char *buffer, DegreeChanges &undo) { apply(plan.second, buffer, undo); }, stats,
          protect);
      ++stats.repair_write_rounds;
      stats.repair_write_max = std::max<uint64_t>(stats.repair_write_max, 1);
    };
    if (!options_.repair_batch_writes || plans.empty()) {
      for (const auto &plan : plans)
        write_one(plan);
      return;
    }

    // The update barrier excludes other writers. Read immutable old pages in
    // chunks, then group consecutive writes with disjoint indegree targets.
    // A new group starts after all completions and commits of the preceding one.
    using Iterator = DeletePlans::const_iterator;
    struct Draft {
      AtomicDegreeLedger::Transaction transaction;
      DegreeCounters counters{};
      Pending pending;
      explicit Draft(DualUpdate &owner) : transaction(owner.ledger_), pending{&owner, transaction, counters, {}, {}} {
      }
    };
    std::vector<std::unique_ptr<Page>> before, payloads;
    for (size_t i = 0; i < read_batch_pages; ++i) {
      before.push_back(std::make_unique<Page>(false));
      payloads.push_back(std::make_unique<Page>(false));
    }
    std::vector<Iterator> chunk;
    std::vector<uint64_t> numbers, versions;
    std::vector<Page *> buffers;
    for (auto it = plans.begin(); it != plans.end();) {
      chunk.clear();
      numbers.clear();
      buffers.clear();
      for (; it != plans.end() && chunk.size() < read_batch_pages; ++it) {
        buffers.push_back(before[chunk.size()].get());
        numbers.push_back(it->first);
        chunk.push_back(it);
      }
      store_->read_many(File::topology, numbers, buffers, stats, versions);
      for (size_t first = 0; first < chunk.size();) {
        std::unordered_set<uint32_t> targets;
        std::vector<std::unique_ptr<Draft>> drafts;
        std::vector<PageStore::TopologyWrite> writes;
        size_t i = first;
        for (; i < chunk.size(); ++i) {
          auto draft = std::make_unique<Draft>(*this);
          auto *payload = payloads[i - first].get();
          std::memcpy(payload->data(), before[i]->data(), page_bytes);
          DegreeChanges undo;
          auto *previous = pending_;
          pending_ = &draft->pending;
          try {
            apply(chunk[i]->second, payload->data(), undo);
          } catch (...) {
            pending_ = previous;
            throw;
          }
          pending_ = previous;
          if (std::any_of(undo.begin(), undo.end(), [&](const auto &change) { return targets.count(change.id); }))
            break;
          for (const auto &change : undo)
            targets.insert(change.id);
          auto *ready = draft.get();
          writes.push_back({numbers[i], versions[i], payload,
                            [&, ready] {
                              return ready->transaction.reserve(
                                  [&](uint32_t id) { return protect && !deleted_.test(id); });
                            },
                            [&, ready] {
                              ready->transaction.commit();
                              update_incoming(ready->pending.reverse, stats);
                              for (const auto &[id, mask] : ready->pending.refresh)
                                stale_masks_[id].store(mask, std::memory_order_relaxed);
                            }});
          drafts.push_back(std::move(draft));
        }
        if (!store_->compare_write_topology_batch(writes, stats)) {
          drafts.clear();  // Roll back outstanding reservations before retrying.
          for (size_t retry = first; retry < i; ++retry)
            write_one(*chunk[retry]);
        }
        first = i;
      }
    }
  }

  void DualUpdate::consolidate(IOStats &stats, unsigned threads) {
#ifdef HVS_PROFILE_PHASES
    const auto plan_begin = profile_now();
    const auto prior_prune_ns = stats.consolidate_prune_ns;
    RepairProbe serial_probe(options_.repair_stage_profile, stats);
#endif
    require(threads, "missing merge workers");
#ifdef HVS_CONCURRENT_QUERY
    std::unique_lock<std::shared_mutex> visibility(options_.concurrent_query ? update_mutex_ : batch_mutex_);
#else
    std::unique_lock<std::shared_mutex> visibility(batch_mutex_);
#endif
    require(!failed_batch_, "delete after failed update batch");
    std::unique_lock<std::shared_mutex> merging(merge_mutex_);
    std::unique_ptr<uint64_t[]> frozen;
    uint32_t frozen_count;
    {
      std::lock_guard<std::mutex> guard(deletion_mutex_);
      frozen = deleted_.snapshot();
      frozen_count = marked_count_.load(std::memory_order_relaxed);
    }
    auto dead = [&](uint32_t id) { return bool((frozen[id / 64] >> (id % 64)) & 1); };
    uint32_t n = allocated();
#ifdef HVS_CONCURRENT_QUERY
    const uint32_t newly_deleted = frozen_count - merged_count_.load(std::memory_order_relaxed);
    const bool has_rate_limit =
        options_.concurrent_query && concurrent_hooks_ && concurrent_hooks_->acquire_update_tokens && newly_deleted > 0;
    std::atomic<bool> aborted_early{false};
#endif
    // Save only deleted-node neighborhoods needed for bypassing them. This is
    // bounded by the deletion set, not by the full live topology.
    std::map<uint64_t, std::vector<uint32_t>> live_affected;
    std::map<uint64_t, std::vector<uint32_t>> rows_to_clear;
    std::unordered_map<uint32_t, std::vector<uint32_t>> deleted_neighbors;
    auto live = [&](uint32_t id) { return committed_.test(id) && !dead(id); };
    const auto topology = options_.repair_block_mib
                              ? audit_topology(stats)
                              : std::vector<std::vector<uint32_t> >{};
    const bool active_repair = options_.acar_angle != 0;
    const bool have_incoming = !incoming_.empty();
    const bool batched_scan =
        !have_incoming && options_.repair_parallel_plan && topology.empty() && !options_.edge_distances;
    const bool use_deleted_rows = !active_repair || options_.repair_expand_deleted_only;
    const bool batch_deleted_rows =
        use_deleted_rows && topology.empty() && (batched_scan || options_.repair_expand_deleted_only);
    const std::vector<uint32_t> empty_incoming;
    auto incoming_of = [&](uint32_t id) -> const std::vector<uint32_t> & {
      return have_incoming ? incoming_[id] : empty_incoming;
    };
    auto has_incoming_edge = [&](uint32_t id) {
      return have_incoming ? !incoming_[id].empty() : degree_count(id) != 0;
    };
    auto deleted_row = [&](uint32_t id, Context &context) {
      auto row = topology.empty() ? neighbors(id, context) : topology[id];
      row.erase(std::remove_if(row.begin(), row.end(), [&](uint32_t v) { return !live(v); }), row.end());
      return row;
    };
    for (uint32_t id = 0; id < n; ++id) {
      if (!committed_.test(id) || !dead(id) || consolidated(id))
        continue;
      rows_to_clear[topology_loc_[id] / topo_per_page_].push_back(id);
      if (have_incoming) {
        for (auto source : incoming_[id])
          if (live(source))
            live_affected[topology_loc_[source] / topo_per_page_].push_back(source);
      }
      if (use_deleted_rows && !batch_deleted_rows) {
        Context context(*store_, stats);
        deleted_neighbors.emplace(id, deleted_row(id, context));
      }
    }
    const auto scan_start = profile_now();
    auto parallel_plan = [&](uint64_t count, auto consume) {
      std::vector<IOStats> local(threads);
      std::vector<std::exception_ptr> errors(threads);
#ifdef HVS_CONCURRENT_QUERY
      if (options_.concurrent_query) {
        ensure_update_pool(threads);
        const uint64_t chunks = (count + read_batch_pages - 1) / read_batch_pages;
        std::vector<std::future<void>> futures;
        futures.reserve(threads);
        for (unsigned w = 0; w < threads; ++w) {
          futures.push_back(update_pool_->submit([&, w, chunks](unsigned) {
            const uint64_t c_begin = chunks * w / threads;
            const uint64_t c_end = chunks * (w + 1) / threads;
            for (uint64_t c = c_begin; c < c_end; ++c) {
              if (errors[w])
                continue;
              const uint64_t first = c * read_batch_pages;
              try {
                auto &io = local[w];
                Context context(*store_, io);
                const auto end = std::min<uint64_t>(count, first + read_batch_pages);
                consume(first, end, w, context, io);
              } catch (...) {
                errors[w] = std::current_exception();
              }
            }
          }));
        }
        for (auto &f : futures)
          f.get();
      } else
#endif
      {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (uint64_t first = 0; first < count; first += read_batch_pages) {
          const auto worker = omp_get_thread_num();
          if (errors[worker])
            continue;
          try {
            auto &io = local[worker];
            Context context(*store_, io);
            const auto end = std::min<uint64_t>(count, first + read_batch_pages);
            consume(first, end, worker, context, io);
          } catch (...) {
            errors[worker] = std::current_exception();
          }
        }
      }
      for (const auto &error : errors)
        if (error)
          std::rethrow_exception(error);
      for (const auto &io : local) {
        stats.add_repair_worker(io);
        stats.repair_multi_affected += io.repair_multi_affected;
        stats.repair_deleted_edges += io.repair_deleted_edges;
      }
    };
    if (batch_deleted_rows && !rows_to_clear.empty()) {
      std::vector<decltype(rows_to_clear)::const_iterator> deleted_pages;
      deleted_pages.reserve(rows_to_clear.size());
      for (auto it = rows_to_clear.cbegin(); it != rows_to_clear.cend(); ++it)
        deleted_pages.push_back(it);

      // One worker owns each physical page. Publish the collected rows only
      // after all readers have finished, before planning the live repairs.
      std::vector<decltype(deleted_neighbors)> deleted_by_worker(threads);
      parallel_plan(deleted_pages.size(),
                    [&](uint64_t first, uint64_t end, unsigned worker, Context &context, IOStats &) {
        std::vector<uint64_t> physical;
        physical.reserve(end - first);
        for (auto page = first; page < end; ++page)
          physical.push_back(deleted_pages[page]->first);
        context.prefetch(File::topology, physical);
        auto &rows = deleted_by_worker[worker];
        for (auto page = first; page < end; ++page)
          for (auto id : deleted_pages[page]->second)
            rows.emplace(id, deleted_row(id, context));
      });
      deleted_neighbors.reserve(frozen_count - merged_count_.load(std::memory_order_relaxed));
      for (auto &rows : deleted_by_worker)
        deleted_neighbors.merge(rows);
    }
    std::vector<std::vector<uint32_t>> planned_neighbors;
    if (!have_incoming) {
      const uint64_t page_count = pages(n, topo_per_page_);
      std::vector<std::vector<uint32_t>> affected_pages(page_count);
      if (batched_scan)
        planned_neighbors.resize(n);
      auto scan = [&](uint64_t page, Context &context, IOStats &io) {
        for (uint32_t id = page * topo_per_page_; id < std::min<uint64_t>(n, (page + 1) * topo_per_page_); ++id) {
          if (!live(id))
            continue;
          std::vector<uint32_t> uncached;
          if (topology.empty())
            uncached = neighbors(id, context);
          const auto &row = topology.empty() ? uncached : topology[id];
          const auto affected = std::count_if(row.begin(), row.end(), dead);
          if (affected) {
            affected_pages[page].push_back(id);
            io.repair_deleted_edges += affected;
            io.repair_multi_affected += affected > 1;
            if (batched_scan)
              planned_neighbors[id] = std::move(uncached);
          }
        }
      };
      if (batched_scan) {
        parallel_plan(page_count, [&](uint64_t first, uint64_t end, unsigned, Context &context, IOStats &io) {
#ifdef HVS_CONCURRENT_QUERY
          if (has_rate_limit && page_count > 0) {
            if (aborted_early.load(std::memory_order_relaxed))
              return;
            const double scan_cost = (0.01 * double(newly_deleted)) * double(end - first) / double(page_count);
            if (!concurrent_hooks_->acquire_update_tokens(scan_cost)) {
              aborted_early.store(true, std::memory_order_release);
              return;
            }
          }
#endif
          std::vector<uint64_t> physical;
          for (uint32_t id = first * topo_per_page_; id < std::min<uint64_t>(n, end * topo_per_page_); ++id)
            physical.push_back(topology_loc_[id] / topo_per_page_);
          context.prefetch(File::topology, physical);
          for (auto page = first; page < end; ++page)
            scan(page, context, io);
        });
#ifdef HVS_CONCURRENT_QUERY
        if (aborted_early.load(std::memory_order_acquire))
          return;
#endif
      } else {
        for (uint64_t page = 0; page < page_count; ++page) {
          Context context(*store_, stats);
          scan(page, context, stats);
        }
      }
      for (uint64_t page = 0; page < page_count; ++page)
        if (!affected_pages[page].empty())
          live_affected.emplace(page, std::move(affected_pages[page]));
      stats.repair_scan_ns += profile_now() - scan_start;
    }
    // Candidate formation sees the frozen, pre-repair rows for every affected node.
    DeletePlans plans;
    struct RepairGroup {
      const std::vector<uint32_t> &sources;
      DeletePlans::mapped_type &output;
      size_t score_offset;
    };
    const bool reuse_entry = options_.repair_entry_reuse && options_.acar_angle && !center_sum_.empty() &&
                             !options_.scan_live_center && !options_.repair_block_mib && !options_.repair_plan_only;
    size_t score_count = 0;
    std::vector<RepairGroup> groups;
    groups.reserve(live_affected.size());
    for (auto &affected : live_affected) {
      auto &sources = affected.second;
      std::sort(sources.begin(), sources.end());
      if (have_incoming) {
        stats.repair_deleted_edges += sources.size();
        for (auto it = sources.begin(); it != sources.end();) {
          const auto next = std::upper_bound(it, sources.end(), *it);
          stats.repair_multi_affected += next - it > 1;
          it = next;
        }
      }
      sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
      groups.push_back({sources, plans[affected.first], score_count});
      if (reuse_entry)
        score_count += sources.size();
    }
    std::vector<double> removed(center_sum_.size());
    uint32_t removed_count = 0;
    auto read_center_delta = [&] {
#ifdef HVS_PROFILE_PHASES
      const auto delta_begin = profile_now();
      const auto read_before = stats.read_pages[static_cast<unsigned>(File::coordinates)];
#endif
      for (const auto &page : rows_to_clear) {
        Context context(*store_, stats);
        for (auto id : page.second) {
          const auto &xy = coordinates(id, context);
          for (size_t j = 0; j < xy.size(); ++j)
            removed[j] += xy[j];
          ++removed_count;
        }
      }
      require(removed_count < center_count_, "cannot delete all live coordinates");
#ifdef HVS_PROFILE_PHASES
      stats.center_delta_ns += profile_now() - delta_begin;
      stats.center_delta_pages += stats.read_pages[static_cast<unsigned>(File::coordinates)] - read_before;
#endif
    };
    std::vector<float> score_center;
    std::vector<Entry> repaired_scores(score_count);
    if (reuse_entry) {
      read_center_delta();
      score_center.resize(center_sum_.size());
      for (size_t j = 0; j < score_center.size(); ++j)
        score_center[j] = float((center_sum_[j] - removed[j]) / (center_count_ - removed_count));
    }
    const auto &frozen_neighbors = deleted_neighbors;
    struct CandidateUsage {
      std::vector<uint64_t> bits;
      std::vector<uint32_t> trace;
      uint64_t uses = 0;
    };
    std::vector<CandidateUsage> usage(threads);
    if (options_.repair_usage)
      for (auto &lane : usage)
        lane.bits.resize((n + 63) / 64);
    auto repair_node = [&](uint32_t id, IOStats &stats, unsigned worker,
                           const RepairCoordinates *resident, Entry *entry = nullptr) {
#ifdef HVS_PROFILE_PHASES
        const auto repair_begin = profile_now();
        RepairProbe row_probe(options_.repair_stage_profile, stats);
        RepairStep steps[4];
        const uint64_t source_before = stats.repair_source_pairs;
        const uint64_t candidate_before = stats.repair_candidate_pairs;
        const uint64_t shortlist_before = stats.repair_shortlist_pairs;
        PruneCounts prune_counts;
        auto *counts = options_.repair_stage_profile ? &prune_counts : nullptr;
#else
        PruneCounts *counts = nullptr;
#endif
        Context context(*store_, stats, resident);
        context.simd_repair = options_.repair_simd_exact;
        const bool adc = options_.repair_mixed == 1;
        auto &observed_pq = context.scratch.repair_pq_ids;
        if (adc || options_.repair_expand_adc)
          observed_pq.clear();
        bool adc_ready = false;
        auto source_adc = [&](uint32_t v) {
          if (!adc_ready) {
            const auto &xy = coordinates(id, context);
            context.scratch.repair_adc.x.reset(pq1_, xy.data());
            context.scratch.repair_adc.y.reset(pq2_, xy.data() + d1_);
            adc_ready = true;
          }
          observed_pq.insert(v);
          const auto *code = pq_code(v, context);
          ++stats.distance_pairs;
          return DistancePair{
            context.scratch.repair_adc.x.distance(pq1_, code),
            context.scratch.repair_adc.y.distance(pq2_, code + chunks1_)
          };
        };
        auto source_distance = [&](uint32_t v) {
          ++stats.repair_source_pairs;
          if (adc)
            return source_adc(v);
          return options_.exact_reprune ? exact_pair(id, v, context)
                                        : pq_pair(id, v, context);
        };
        PairDistance mixed_distance;
        if (options_.repair_distance_stats || options_.repair_mixed) {
          mixed_distance = [&](uint32_t a, uint32_t b) {
            if (a == id || b == id)
              return source_distance(a == id ? b : a);
            ++stats.repair_candidate_pairs;
            return options_.repair_mixed || !options_.exact_reprune
                       ? pq_pair(a, b, context)
                       : exact_pair(a, b, context);
          };
        }
        std::vector<Edge> row;
        if (topology.empty() && planned_neighbors.empty()) {
          row = edges(id, context);
        } else {
          const auto &neighbors = planned_neighbors.empty() ? topology[id] : planned_neighbors[id];
          row.reserve(neighbors.size());
          for (auto neighbor : neighbors)
            row.push_back({ neighbor });
        }
        std::vector<uint32_t> candidates;
        std::vector<Edge> stored;
        auto add = [&](const Edge &edge) {
          if (live(edge.id) && edge.id != id) {
            candidates.push_back(edge.id);
            if (options_.edge_distances)
              stored.push_back(edge);
          }
        };
        for (const auto &edge : row)
          add(edge);
        unsigned tier = 0;
        size_t preserved = 0;
        if (!active_repair) {
          for (const auto &edge : row) {
            auto found = frozen_neighbors.find(edge.id);
            if (found != frozen_neighbors.end())
              candidates.insert(candidates.end(), found->second.begin(), found->second.end());
          }
#ifdef HVS_PROFILE_PHASES
          row_probe.take(steps[0]);
#endif
        } else {
          const auto out = candidates.size();
          const bool has_inbound = has_incoming_edge(id);
          tier = has_inbound && out >= options_.degree * 2 / 3 ? 0 : has_inbound && out >= options_.degree / 2 ? 1 : 2;
          ++stats.repair_rows[tier];
          for (auto v : incoming_of(id)) {
            if (!live(v) || v == id)
              continue;
            candidates.push_back(v);
            if (options_.edge_distances) {
              auto incoming_row = edges(v, context);
              auto forward =
                  std::find_if(incoming_row.begin(), incoming_row.end(), [=](const Edge &e) { return e.id == id; });
              require(forward != incoming_row.end(), "reverse source did not contain the edge");
              stored.push_back({v, forward->ranges, forward->distance});
            }
          }
          if (options_.expanded_only_prefilter)
            preserved = candidates.size();
#ifdef HVS_PROFILE_PHASES
          row_probe.take(steps[0]);
#endif
          if (tier || options_.repair_expand_all_tiers) {
            const auto original_count = candidates.size();
            std::unordered_set<uint32_t> seen(candidates.begin(), candidates.end());
            auto collect = [&](const std::vector<uint32_t> &targets) {
              for (auto target : targets) {
                if (target == id || !live(target) || !seen.insert(target).second)
                  continue;
                candidates.push_back(target);
                if (options_.repair_expand_limit && candidates.size() - original_count >= options_.repair_expand_limit)
                  return true;
                if (!options_.repair_expand_deleted_only && tier == 2 &&
                    candidates.size() >= options_.construction_depth * 3 / 2)
                  break;
              }
              return false;
            };
            auto collect_deleted = [&](uint32_t parent) {
              const auto found = frozen_neighbors.find(parent);
              return found != frozen_neighbors.end() && collect(found->second);
            };
            if (options_.repair_expand_deleted_only && !options_.repair_expand_limit) {
              for (const auto &edge : row)
                if (dead(edge.id))
                  collect_deleted(edge.id);
            } else {
              std::vector<pipeann::NeighborH> distances;
              if (adc || options_.repair_expand_adc) {
                std::vector<uint32_t> targets;
                targets.reserve(row.size());
                for (const auto &edge : row)
                  targets.push_back(edge.id);
                prefetch_pq(targets, context);
              } else if (options_.repair_batch_reads && !options_.edge_distances) {
                std::vector<uint64_t> pages{coordinate_loc_[id] / coord_per_page_};
                for (const auto &edge : row)
                  pages.push_back(coordinate_loc_[edge.id] / coord_per_page_);
                context.prefetch(File::coordinates, pages);
              }
              for (const auto &edge : row) {
                DistancePair d;
                if (options_.edge_distances) {
                  d = edge.distance;
                } else if (options_.repair_expand_adc) {
                  ++stats.repair_source_pairs;
                  d = source_adc(edge.id);
                } else {
                  d = source_distance(edge.id);
                }
                distances.emplace_back(edge.id, d.first, d.second, true, 0);
              }
              auto by_layer = pareto_order(std::move(distances), row.size());
              std::set<int> affected_layers;
              for (const auto &edge : by_layer)
                if (dead(edge.id))
                  affected_layers.insert(edge.layer);
              require(!affected_layers.empty(), "affected repair without a deleted Pareto layer");
              auto expands = [&](const auto &edge) {
                if (options_.repair_expand_deleted_only)
                  return dead(edge.id);
                return tier == 1 ? affected_layers.count(edge.layer) != 0 : edge.layer >= *affected_layers.begin();
              };
              if (options_.repair_batch_reads && topology.empty() && !options_.repair_expand_deleted_only) {
                std::vector<uint64_t> pages;
                for (const auto &edge : by_layer)
                  if (expands(edge))
                    pages.push_back(topology_loc_[edge.id] / topo_per_page_);
                context.prefetch(File::topology, pages);
              }
              for (const auto &edge : by_layer) {
                if (!expands(edge))
                  continue;
                if (options_.repair_expand_deleted_only) {
                  if (collect_deleted(edge.id))
                    break;
                } else if (topology.empty() ? collect(neighbors(edge.id, context)) : collect(topology[edge.id])) {
                  break;
                }
              }
            }
          }
        }
#ifdef HVS_PROFILE_PHASES
        row_probe.take(steps[1]);
#endif
        if (options_.delete_prefilter &&
            candidates.size() - preserved > options_.delete_prefilter) {
#ifdef HVS_PROFILE_PHASES
          const auto prefilter_start = profile_now();
#endif
          std::vector<uint32_t> eligible(candidates.begin() + preserved,
                                         candidates.end());
          std::sort(eligible.begin(), eligible.end());
          eligible.erase(std::unique(eligible.begin(), eligible.end()),
                         eligible.end());
          eligible.erase(std::remove(eligible.begin(), eligible.end(), id),
                         eligible.end());
          if (eligible.size() > options_.delete_prefilter) {
            ++stats.prefilter_rows;
            stats.prefilter_pairs += eligible.size();
            stats.prefilter_removed +=
                eligible.size() - options_.delete_prefilter;
            auto ids = eligible;
            if (!adc)
              ids.push_back(id);
            prefetch_pq(ids, context);
            std::vector<pipeann::NeighborH> rated;
            rated.reserve(eligible.size());
            for (auto candidate : eligible) {
              ++stats.repair_shortlist_pairs;
              const auto distance =
                  adc ? source_adc(candidate) : pq_pair(id, candidate, context);
              rated.emplace_back(candidate, distance.first, distance.second, true, 0);
            }
            auto ranked = pareto_order(std::move(rated), options_.delete_prefilter);
            candidates.resize(preserved);
            if (preserved) {
              std::sort(candidates.begin(), candidates.end());
              candidates.erase(
                  std::unique(candidates.begin(), candidates.end()),
                  candidates.end());
              stats.prefilter_protected += candidates.size();
            }
            for (const auto &candidate : ranked)
              candidates.push_back(candidate.id);
          }
#ifdef HVS_PROFILE_PHASES
          const auto prefilter_time = profile_now() - prefilter_start;
          stats.prefilter_ns += prefilter_time;
          if (active_repair)
            stats.repair_prefilter_ns[tier] += prefilter_time;
#endif
        }
#ifdef HVS_PROFILE_PHASES
        row_probe.take(steps[2]);
        const auto prune_begin = profile_now();
#endif
        std::vector<Edge> replacement;
        if (options_.repair_plan_only) {
          bool needs_source = false;
          for (auto v : candidates)
            if (v != id) {
              observed_pq.insert(v);
              needs_source = true;
            }
          if (needs_source && !adc_ready)
            (void)coordinates(id, context);
        } else {
          replacement = select(id, candidates, options_.exact_reprune, context,
                               stored, nullptr, false, false,
                               mixed_distance ? &mixed_distance : nullptr, counts);
        }
#ifdef HVS_PROFILE_PHASES
        if (counts) {
          row_probe.take(steps[3]);
          ++stats.repair_tier_nodes[tier];
          for (unsigned step = 0; step < 4; ++step)
            stats.repair_steps[tier][step].add(steps[step]);
          stats.repair_tier_distances[tier][0] += stats.repair_source_pairs - source_before;
          stats.repair_tier_distances[tier][1] += stats.repair_candidate_pairs - candidate_before;
          stats.repair_tier_distances[tier][2] += stats.repair_shortlist_pairs - shortlist_before;
          stats.repair_tier_ranges[tier][0] += counts->candidates;
          stats.repair_tier_ranges[tier][1] += counts->interval_solves;
        }
#endif
        if (entry) {
          const auto &xy = coordinates(id, context);
          *entry = {id, center_distance(xy.data(), score_center.data(), d1_, true),
                    center_distance(xy.data() + d1_, score_center.data() + d1_, d2_, true)};
        }
        if (adc && !observed_pq.empty()) {
          auto &used_pages = context.scratch.candidate_pages;
          used_pages.clear();
          for (auto candidate : observed_pq)
            used_pages.push_back(pq_position(candidate) / pq_per_page_);
          std::sort(used_pages.begin(), used_pages.end());
          const auto end = std::unique(used_pages.begin(), used_pages.end());
          stats.repair_pq_codes += observed_pq.size();
          stats.repair_pq_pages += end - used_pages.begin();
        }
        if (!options_.repair_coordinate_trace.empty()) {
          auto &trace = usage[worker].trace;
          trace.push_back(id);
          trace.push_back(context.scratch.vector_index.size());
          for (const auto &entry : context.scratch.vector_index)
            trace.push_back(entry.first);
        }
        if (options_.repair_usage) {
          auto &lane = usage[worker];
          for (const auto &entry : context.scratch.vector_index) {
            const auto candidate = entry.first;
            if (candidate == id)
              continue;
            lane.bits[candidate / 64] |= uint64_t(1) << (candidate % 64);
            ++lane.uses;
          }
        }
#ifdef HVS_PROFILE_PHASES
        stats.consolidate_prune_ns += profile_now() - prune_begin;
        if (active_repair)
          stats.repair_ns[tier] += profile_now() - repair_begin;
#endif
        return replacement;
    };
#ifdef HVS_PROFILE_PHASES
    serial_probe.take(stats.repair_serial[0]);
    const auto repair_start = profile_now();
    const auto reads_before =
        std::array<uint64_t, file_count>{stats.read_io_ns[0], stats.read_io_ns[1], stats.read_io_ns[2]};
    const auto locks_before = stats.page_lock_wait_ns;
#endif
    stats.consolidate_threads = 1;
    auto parallel_repair = [&](size_t count, auto work) {
      if (threads == 1) {
#ifdef HVS_PROFILE_PHASES
        const auto cpu_start = thread_cpu_ns();
#endif
        for (size_t i = 0; i < count; ++i)
          work(i, stats, 0);
#ifdef HVS_PROFILE_PHASES
        stats.repair_cpu_ns += thread_cpu_ns() - cpu_start;
#endif
        return;
      }
      std::vector<IOStats> worker_stats(threads);
      std::vector<std::exception_ptr> errors(threads);
      std::atomic<bool> failed{false};
#ifdef HVS_CONCURRENT_QUERY
      if (options_.concurrent_query) {
        ensure_update_pool(threads);
        stats.consolidate_threads = threads;
        std::atomic<size_t> next_item{0};
        std::vector<std::future<void>> futures;
        futures.reserve(threads);
        for (unsigned w = 0; w < threads; ++w) {
          futures.push_back(update_pool_->submit([&, w](unsigned) {
#ifdef HVS_PROFILE_PHASES
            const auto cpu_start = thread_cpu_ns();
#endif
            for (;;) {
              const size_t base = next_item.fetch_add(8, std::memory_order_relaxed);
              if (base >= count || failed.load(std::memory_order_relaxed) ||
                  aborted_early.load(std::memory_order_relaxed))
                break;
              const size_t lim = std::min<size_t>(count, base + 8);
              for (size_t i = base; i < lim; ++i) {
                if (failed.load(std::memory_order_relaxed) || aborted_early.load(std::memory_order_relaxed))
                  break;
                try {
                  work(i, worker_stats[w], w);
                } catch (...) {
                  errors[w] = std::current_exception();
                  failed.store(true, std::memory_order_relaxed);
                }
              }
            }
#ifdef HVS_PROFILE_PHASES
            worker_stats[w].repair_cpu_ns += thread_cpu_ns() - cpu_start;
#endif
          }));
        }
        for (auto &f : futures)
          f.get();
      } else
#endif
      {
#pragma omp parallel num_threads(threads)
        {
          const unsigned worker = omp_get_thread_num();
#pragma omp single
          stats.consolidate_threads = omp_get_num_threads();
#ifdef HVS_PROFILE_PHASES
          const auto cpu_start = thread_cpu_ns();
#endif
#pragma omp for schedule(dynamic, 8)
          for (size_t i = 0; i < count; ++i) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              work(i, worker_stats[worker], worker);
            }
            catch (...) {
              errors[worker] = std::current_exception();
              failed.store(true, std::memory_order_relaxed);
            }
          }
#ifdef HVS_PROFILE_PHASES
          worker_stats[worker].repair_cpu_ns += thread_cpu_ns() - cpu_start;
#endif
        }
      }
      require(stats.consolidate_threads == threads, "OpenMP did not start the requested repair team");
      for (const auto &error : errors)
        if (error)
          std::rethrow_exception(error);
      for (const auto &worker : worker_stats)
        stats.add_repair_worker(worker);
    };
    const auto coordinate_file = static_cast<unsigned>(File::coordinates);
    const auto coordinate_start = stats.read_pages[coordinate_file];
    if (!options_.repair_block_mib) {
      const bool load_pq = options_.repair_pq && !options_.dram;
      if (load_pq) {
        const auto start = profile_now();
        store_->begin_read_cache(File::pq, 100, stats);
        stats.repair_pq_load_ns += profile_now() - start;
      }
      try {
#ifdef HVS_CONCURRENT_QUERY
        size_t total_repairs = 0;
        for (const auto &g : groups)
          total_repairs += g.sources.size();
        const double point_equiv =
            (total_repairs > 0 && newly_deleted > 0) ? (double(newly_deleted) / double(total_repairs)) : 0.0;
        const bool exact_repair =
            concurrent_hooks_ != nullptr && concurrent_hooks_->exact_repair_pacing;
        const double repair_token_cost =
            (has_rate_limit && total_repairs > 0)
                ? ((exact_repair ? 1.0 : 0.97) * double(newly_deleted) / double(total_repairs))
                : 0.0;
#endif
        parallel_repair(groups.size(),
                        [&](size_t i, IOStats &local, unsigned lane) {
          const auto &group = groups[i];
          if (options_.repair_plan_only) {
            for (auto id : group.sources)
              (void)repair_node(id, local, lane, nullptr);
            return;
          }
          group.output.reserve(group.sources.size());
          for (size_t row = 0; row < group.sources.size(); ++row) {
#ifdef HVS_CONCURRENT_QUERY
            if (repair_token_cost > 0.0) {
              if (!concurrent_hooks_->acquire_update_tokens(repair_token_cost)) {
                aborted_early.store(true, std::memory_order_release);
                return;
              }
            }
#endif
            const auto id = group.sources[row];
            auto *entry = reuse_entry ? &repaired_scores[group.score_offset + row] : nullptr;
            group.output.emplace_back(id, repair_node(id, local, lane, nullptr, entry));
#ifdef HVS_CONCURRENT_QUERY
            if (options_.concurrent_query && concurrent_hooks_ && concurrent_hooks_->on_repair_node_done &&
                point_equiv > 0.0)
              concurrent_hooks_->on_repair_node_done(point_equiv);
#endif
          }
        });
      }
      catch (...) {
        if (load_pq)
          store_->end_read_cache();
        throw;
      }
      if (load_pq)
        store_->end_read_cache();
#ifdef HVS_CONCURRENT_QUERY
      if (aborted_early.load(std::memory_order_acquire))
        return;
#endif
    } else {
      const auto begin = profile_now();
      const auto limit =
          (uint64_t(options_.repair_block_mib) << 20) / page_bytes;
      std::vector<uint32_t> jobs;
      for (const auto &group : groups)
        jobs.insert(jobs.end(), group.sources.begin(), group.sources.end());
      std::sort(jobs.begin(), jobs.end(), [&](uint32_t a, uint32_t b) {
        return pq_position(a) < pq_position(b);
      });
      struct Batch {
        size_t first, end;
        std::vector<uint64_t> pages;
      };
      const size_t physical_pages = pages(n, coord_per_page_);
      std::vector<Batch> blocks;
      std::vector<uint8_t> included(physical_pages);
      std::vector<uint64_t> needed;
      Batch block{ 0, 0, {} };
      auto finalize = [&] {
        for (auto page : block.pages)
          included[page] = false;
        std::sort(block.pages.begin(), block.pages.end());
        const auto end = block.end;
        blocks.push_back(std::move(block));
        block = { end, end, {} };
      };
      for (auto id : jobs) {
        needed.clear();
        auto add_page = [&](uint32_t node) {
          needed.push_back(coordinate_loc_[node] / coord_per_page_);
        };
        add_page(id);
        if (!active_repair) {
          for (auto v : topology[id]) {
            if (live(v)) {
              add_page(v);
            } else {
              const auto it = frozen_neighbors.find(v);
              if (it != frozen_neighbors.end())
                for (auto target : it->second)
                  add_page(target);
            }
          }
        } else {
          size_t old_live = 0;
          // The exact Pareto layers depend on distances. Include all
          // coordinates the original repair could use, then apply its exact
          // layer and candidate decisions after the block is resident.
          for (auto v : topology[id]) {
            old_live += live(v);
            add_page(v);
          }
          for (auto v : incoming_of(id))
            if (live(v))
              add_page(v);
          if (options_.repair_expand_all_tiers || !has_incoming_edge(id) || old_live < options_.degree * 2 / 3)
            for (auto edge : topology[id])
              for (auto v : topology[edge])
                if (live(v))
                  add_page(v);
        }
        std::sort(needed.begin(), needed.end());
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        require(needed.size() <= limit,
                "one repair exceeds the coordinate block budget");
        const auto added =
            std::count_if(needed.begin(), needed.end(),
                          [&](uint64_t page) { return !included[page]; });
        if (block.pages.size() + added > limit)
          finalize();
        for (auto page : needed)
          if (!included[page]) {
            included[page] = true;
            block.pages.push_back(page);
          }
        ++block.end;
      }
      if (block.end > block.first)
        finalize();
      stats.repair_block_plan_ns += profile_now() - begin;
      RepairCoordinates resident(physical_pages, options_.coord_page_bytes);
      std::vector<std::vector<Edge> > outputs(jobs.size());
      for (const auto &batch : blocks) {
        resident.preload(*store_, batch.pages, stats);
        parallel_repair(batch.end - batch.first,
                        [&](size_t i, IOStats &local, unsigned lane) {
          const auto job = i + batch.first;
          outputs[job] = repair_node(jobs[job], local, lane, &resident);
        });
      }
      for (size_t i = 0; i < jobs.size(); ++i)
        plans[topology_loc_[jobs[i]] / topo_per_page_]
            .emplace_back(jobs[i], std::move(outputs[i]));
      for (auto &entry : plans)
        std::sort(
            entry.second.begin(), entry.second.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
    }
    stats.repair_coordinate_pages +=
        stats.read_pages[coordinate_file] - coordinate_start;
    require(!options_.repair_pq || !stats.repair_coordinate_pages,
            "PQ repair fetched exact coordinates");
    for (const auto &group : groups)
      stats.repair_nodes += group.sources.size();
    if (options_.repair_plan_only)
      return;
    if (!options_.repair_coordinate_trace.empty()) {
      const auto &path = options_.repair_coordinate_trace;
      require(!std::filesystem::exists(path),
              "coordinate trace already exists");
      std::ofstream trace(path, std::ios::binary);
      trace.write("HVSRLOC1", 8);
      put(trace, n);
      put(trace, (d1_ + d2_) * uint32_t(sizeof(float)));
      put(trace, uint32_t(stats.repair_nodes));
      for (const auto &lane : usage)
        if (!lane.trace.empty())
          trace.write(reinterpret_cast<const char *>(lane.trace.data()),
                      lane.trace.size() * sizeof(uint32_t));
      require(bool(trace), "coordinate trace write failed");
    }
    if (options_.repair_usage && !usage.empty()) {
      for (const auto &lane : usage)
        stats.repair_candidate_uses += lane.uses;
      for (size_t i = 0; i < usage.front().bits.size(); ++i) {
        uint64_t bits = 0;
        for (const auto &lane : usage)
          bits |= lane.bits[i];
        stats.repair_unique_vectors += __builtin_popcountll(bits);
      }
    }
#ifdef HVS_PROFILE_PHASES
    const auto repair_wall = profile_now() - repair_start;
    stats.consolidate_repair_wall_ns += repair_wall;
    for (unsigned f = 0; f < file_count; ++f)
      stats.repair_read_io_ns[f] += stats.read_io_ns[f] - reads_before[f];
    stats.repair_lock_ns += stats.page_lock_wait_ns - locks_before;
    serial_probe.reset();
#endif
    for (const auto &page : rows_to_clear)
      for (const auto id : page.second)
        plans[page.first].emplace_back(id, std::vector<Edge>{});
#ifdef HVS_PROFILE_PHASES
    serial_probe.take(stats.repair_serial[0]);
    const auto write_begin = profile_now();
    stats.consolidate_plan_ns += write_begin - plan_begin -
                                 (threads == 1 ? stats.consolidate_prune_ns - prior_prune_ns : repair_wall);
#endif
#ifdef HVS_CONCURRENT_QUERY
    if (options_.concurrent_query) {
      const double write_tokens =
          (has_rate_limit && !(concurrent_hooks_ && concurrent_hooks_->exact_repair_pacing))
              ? ((have_incoming ? 0.03 : 0.02) * double(newly_deleted))
              : 0.0;
      publish_delete_draft(plans, live_affected, dead, removed, removed_count, reuse_entry, repaired_scores,
                           read_center_delta, n, frozen_count, stats, write_tokens);
#ifdef HVS_PROFILE_PHASES
      serial_probe.take(stats.repair_serial[2]);
#endif
      return;
    }
#endif
    try {
      write_delete_plans(plans, stats);
    } catch (...) {
      failed_batch_ = true;
      throw;
    }
#ifdef HVS_PROFILE_PHASES
    serial_probe.take(stats.repair_serial[1]);
    const auto entry_begin = profile_now();
    stats.consolidate_write_ns += entry_begin - write_begin;
#endif
    stats.reverse_graph_bytes = incoming_bytes();
    stats.cache_bytes = pq_cache_bytes();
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
      Context context(*store_, stats);
      rebuild_entries(context);
    } else if (!center_sum_.empty()) {
      rescore_live_entries(stats);
    }
#ifdef HVS_PROFILE_PHASES
    stats.consolidate_entry_ns += profile_now() - entry_begin;
#endif
    for (uint32_t id = 0; id < n; ++id)
      if (dead(id))
        consolidated_[id].store(true, std::memory_order_release);
    merged_count_.store(frozen_count, std::memory_order_release);
#ifdef HVS_PROFILE_PHASES
    serial_probe.take(stats.repair_serial[2]);
#endif
  }

  void DualUpdate::snapshot(const std::string &path) {
    std::unique_lock<std::shared_mutex> merging(merge_mutex_);
    std::lock_guard<std::mutex> deleting(deletion_mutex_);
    std::shared_lock<std::shared_mutex> entry(entry_mutex_);
    store_->sync();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(bool(out), "create normal-exit snapshot");
    out.write("HVSUPD2", 8);
    put(out, initial_);
    put(out, allocated());
    put(out, options_.max_points);
    put(out, d1_);
    put(out, d2_);
    put(out, chunks1_);
    put(out, chunks2_);
    auto committed = committed_.snapshot(), deleted = deleted_.snapshot();
    for (uint64_t j = 0; j < committed_.words(); ++j) {
      put(out, committed[j]);
      put(out, deleted[j]);
    }
    for (uint32_t id = 0; id < allocated(); ++id) {
      put(out, tags_[id].load(std::memory_order_acquire));
      put(out, uint8_t(consolidated(id)));
    }
    put(out, uint32_t(entry_frontier_.size()));
    for (auto e : entry_frontier_) {
      put(out, e.id);
      put(out, e.x);
      put(out, e.y);
    }
    out.write(reinterpret_cast<const char *>(center1_.data()), d1_ * 4);
    out.write(reinterpret_cast<const char *>(center2_.data()), d2_ * 4);
    require(bool(out), "snapshot incomplete");
  }
}  // namespace hvs_update
