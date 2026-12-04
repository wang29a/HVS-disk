#include "dual_update.h"
#ifdef HVS_ACTIVE_DIAGNOSIS
#include "native_reverse.h"
#endif

#include <chrono>
#include <exception>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <sys/resource.h>
#include <omp.h>
#include <cblas.h>

using namespace hvs_update;

namespace {
  void ensure(bool condition, const char *message) {
    if (!condition)
      throw std::runtime_error(message);
  }

  struct ClusterOrder {
    std::vector<size_t> ids, lanes;
    uint64_t kmeans_ns = 0, sorting_ns = 0;
  };

  ClusterOrder make_cluster_order(const float *x, const float *y, size_t n,
                                  unsigned dx, unsigned dy, unsigned threads) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const size_t k = std::min<size_t>(256, n);
    const size_t dim = dx + dy;
    std::vector<float> points(n * dim);
    for (size_t i = 0; i < n; ++i) {
      std::copy_n(x + i * dx, dx, points.data() + i * dim);
      std::copy_n(y + i * dy, dy, points.data() + i * dim + dx);
    }
    std::vector<size_t> seeds(n), labels(n), counts(k);
    std::iota(seeds.begin(), seeds.end(), 0);
    std::mt19937 random(20261129);
    std::shuffle(seeds.begin(), seeds.end(), random);
    std::vector<float> centers(k * dim), center_norms(k), sums(k * dim);
    for (size_t c = 0; c < k; ++c)
      std::copy_n(points.data() + seeds[c] * dim, dim,
                  centers.data() + c * dim);
    constexpr size_t block = 128;
    for (unsigned iter = 0; iter < 8; ++iter) {
      for (size_t c = 0; c < k; ++c) {
        const auto *v = centers.data() + c * dim;
        center_norms[c] = std::inner_product(v, v + dim, v, 0.f);
      }
  #pragma omp parallel num_threads(threads)
      {
        std::vector<float> scores(block * k);
  #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i += block) {
          const auto count = std::min(block, n - i);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, k, dim,
                      -2.f, points.data() + i * dim, dim, centers.data(), dim,
                      0.f, scores.data(), k);
          for (size_t j = 0; j < count; ++j) {
            auto *row = scores.data() + j * k;
            for (size_t c = 0; c < k; ++c)
              row[c] += center_norms[c];
            labels[i + j] = std::min_element(row, row + k) - row;
          }
        }
      }
      std::fill(counts.begin(), counts.end(), 0);
      std::fill(sums.begin(), sums.end(), 0.f);
      for (size_t i = 0; i < n; ++i) {
        const auto c = labels[i];
        ++counts[c];
        for (size_t j = 0; j < dim; ++j)
          sums[c * dim + j] += points[i * dim + j];
      }
      for (size_t c = 0; c < k; ++c)
        if (counts[c])
          for (size_t j = 0; j < dim; ++j)
            centers[c * dim + j] = sums[c * dim + j] / counts[c];
    }
    const auto sorted_at = Clock::now();
    std::vector<size_t> offsets(k + 1);
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
    auto cursor = offsets;
    ClusterOrder result;
    result.ids.resize(n);
    for (size_t i = 0; i < n; ++i)
      result.ids[cursor[labels[i]]++] = i;
    result.lanes.push_back(0);
    for (unsigned lane = 1; lane < threads; ++lane) {
      const auto target = n * lane / threads;
      const auto after =
          std::lower_bound(offsets.begin(), offsets.end(), target);
      const auto before = after == offsets.begin() ? after : std::prev(after);
      result.lanes.push_back(target - *before <= *after - target ? *before
                                                                 : *after);
    }
    result.lanes.push_back(n);
    result.kmeans_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        sorted_at - start).count();
    result.sorting_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - sorted_at).count();
    return result;
  }

  template<class T>
  struct Matrix {
    uint32_t n = 0, d = 0;
    std::vector<T> data;
    explicit Matrix(const std::string &path) {
      std::ifstream in(path, std::ios::binary);
      in.read(reinterpret_cast<char *>(&n), sizeof(n));
      in.read(reinterpret_cast<char *>(&d), sizeof(d));
      ensure(n && d && bool(in), "matrix header");
      data.resize(size_t(n) * d);
      in.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T));
      ensure(bool(in) && in.peek() == EOF, "matrix length");
    }
    const T *row(unsigned i) const {
      return data.data() + size_t(i) * d;
    }
  };

  uint64_t audit(DualUpdate &index, bool protect_indegree,
                 uint64_t *unreachable = nullptr,
                 const std::vector<uint32_t> *prior_counts = nullptr,
                 uint64_t *newly_zero = nullptr, uint64_t *stale = nullptr,
                 uint64_t *edges = nullptr, bool check_incoming = false,
                 uint64_t *live_points = nullptr, uint64_t *zero_live = nullptr,
                 uint64_t *interval_width = nullptr) {
    IOStats ignored;
    const auto graph = index.audit_topology(ignored, stale, interval_width);
    const auto history = index.positive_indegree_history();
    std::vector<uint32_t> counts(index.allocated());
    if (edges)
      *edges = 0;
    for (uint32_t id = 0; id < index.allocated(); ++id) {
      ensure(index.committed(id), "uncommitted ID after batch");
      const auto &row = graph[id];
      if (edges)
        *edges += row.size();
      ensure(!index.consolidated(id) || row.empty(), "consolidated node has outgoing edges");
      std::unordered_set<uint32_t> unique;
      for (auto target : row) {
        ensure(target < graph.size() && target != id && !index.consolidated(target) && unique.insert(target).second,
               "invalid graph edge");
        ++counts[target];
      }
    }
    ensure(counts == index.indegree_snapshot(), "indegree ledger mismatch");
    if (check_incoming)
      index.audit_incoming(graph);
    if (live_points && zero_live) {
      *live_points = *zero_live = 0;
      for (uint32_t id = 0; id < graph.size(); ++id) {
        if (!index.deleted(id)) {
          ++*live_points;
          *zero_live += counts[id] == 0;
        }
      }
    }
    uint64_t zero = 0;
    for (uint32_t id = 0; id < index.allocated(); ++id)
      zero += !index.deleted(id) && (id >= index.initial_points() || history[id]) && !counts[id];
    ensure(!protect_indegree || !zero, "new zero indegree");
    if (unreachable) {
      std::vector<uint8_t> reached(graph.size());
      std::vector<uint32_t> queue;
      queue.reserve(graph.size());
      auto visit = [&](uint32_t id) {
        ensure(id < graph.size(), "invalid reachability entry");
        if (!reached[id] && !index.deleted(id)) {
          reached[id] = 1;
          queue.push_back(id);
        }
      };
      for (uint32_t id : index.entries())
        visit(id);
      for (size_t i = 0; i < queue.size(); ++i)
        for (uint32_t id : graph[queue[i]])
          visit(id);
      *unreachable = 0;
      for (uint32_t id = 0; id < graph.size(); ++id)
        *unreachable += !index.deleted(id) && !reached[id];
    }
    if (prior_counts) {
      ensure(newly_zero && prior_counts->size() == counts.size(), "invalid previous indegree counts");
      *newly_zero = 0;
      for (uint32_t id = 0; id < counts.size(); ++id)
        *newly_zero += !index.deleted(id) && (*prior_counts)[id] && !counts[id];
    }
    return zero;
  }

#ifdef HVS_PROFILE_PHASES
  template<size_t N>
  void write_counts(std::ostream &out, const uint64_t (&counts)[N]) {
    out << '[';
    for (size_t i = 0; i < N; ++i)
      out << (i ? "," : "") << counts[i];
    out << ']';
  }

  void write_repair_step(std::ostream &out, const RepairStep &step) {
    out << "{\"cpu_ns\":" << step.cpu_ns << ",\"wall_ns\":" << step.wall_ns << ",\"lock_ns\":" << step.lock_ns
        << ",\"read_ns\":";
    write_counts(out, step.read_ns);
    out << ",\"rounds\":";
    write_counts(out, step.rounds);
    out << ",\"requests\":";
    write_counts(out, step.requests);
    out << '}';
  }
#endif

  void stats(std::ostream &out, const IOStats &work, unsigned pq_bytes = page_bytes) {
    const char *files[] = {"topology", "coordinates", "pq"};
    out << ",\"pq_page_bytes\":" << pq_bytes;
    for (unsigned i = 0; i < file_count; ++i)
      out << ",\"" << files[i] << "_read_pages\":" << work.read_pages[i] << ",\"" << files[i]
          << "_overlay_reads\":" << work.overlay_reads[i] << ",\"" << files[i]
          << "_private_hits\":" << work.private_hits[i] << ",\"" << files[i]
          << "_duplicate_prefetch\":" << work.duplicate_prefetch[i] << ",\"" << files[i]
          << "_write_pages\":" << work.write_pages[i] << ",\"" << files[i]
          << "_write_bytes\":" << work.write_pages[i] * (i == static_cast<unsigned>(File::pq) ? pq_bytes : page_bytes)
          << ",\"backlink_" << files[i] << "_read_pages\":" << work.backlink_read_pages[i] << ",\"backlink_" << files[i]
          << "_overlay_reads\":" << work.backlink_overlay_reads[i];
    out << ",\"backlink_prune_calls\":" << work.backlink_prune_calls;
    out << ",\"coordinate_requests\":" << work.coordinate_requests
        << ",\"repair_nodes\":" << work.repair_nodes
        << ",\"repair_unique_vectors\":" << work.repair_unique_vectors
        << ",\"repair_candidate_uses\":" << work.repair_candidate_uses
        << ",\"repair_blocks\":" << work.repair_blocks
        << ",\"repair_block_peak_bytes\":" << work.repair_block_peak_bytes
        << ",\"repair_block_read_ns\":" << work.repair_block_read_ns
        << ",\"repair_pq_load_ns\":" << work.repair_pq_load_ns
        << ",\"repair_block_plan_ns\":" << work.repair_block_plan_ns
        << ",\"repair_coordinate_pages\":" << work.repair_coordinate_pages
        << ",\"repair_source_pairs\":" << work.repair_source_pairs
        << ",\"repair_candidate_pairs\":" << work.repair_candidate_pairs
        << ",\"repair_shortlist_pairs\":" << work.repair_shortlist_pairs
        << ",\"repair_pq_pages\":" << work.repair_pq_pages
        << ",\"repair_pq_codes\":" << work.repair_pq_codes
        << ",\"repair_multi_affected\":" << work.repair_multi_affected
        << ",\"repair_deleted_edges\":" << work.repair_deleted_edges
        << ",\"entry_score_vectors\":" << work.entry_score_vectors
        << ",\"entry_score_pages\":" << work.entry_score_pages << ",\"entry_score_reused\":" << work.entry_score_reused
        << ",\"repair_write_rounds\":" << work.repair_write_rounds << ",\"repair_write_max\":" << work.repair_write_max
        << ",\"repair_scan_ns\":" << work.repair_scan_ns << ",\"write_batches\":" << work.write_batches
        << ",\"update_cache_hits\":" << work.update_cache_hits
        << ",\"update_cache_misses\":" << work.update_cache_misses
        << ",\"backlink_refresh_ns\":" << work.backlink_refresh_ns
        << ",\"backlink_refresh_rows\":" << work.backlink_refresh_rows
        << ",\"backlink_refresh_prefilter_rows\":"
        << work.backlink_refresh_prefilter_rows
        << ",\"backlink_refresh_coordinates\":"
        << work.backlink_refresh_coordinates;
    out << ",\"distance_pairs\":" << work.distance_pairs
        << ",\"pq_cache_bytes\":" << work.cache_bytes
        << ",\"incoming_bytes\":" << work.reverse_graph_bytes
        << ",\"repair_rows\":[" << work.repair_rows[0] << ','
        << work.repair_rows[1] << ',' << work.repair_rows[2]
        << "],\"interval_ns\":" << work.interval_ns
        << ",\"prefilter_rows\":" << work.prefilter_rows
        << ",\"prefilter_pairs\":" << work.prefilter_pairs
        << ",\"prefilter_removed\":" << work.prefilter_removed
        << ",\"prefilter_protected\":" << work.prefilter_protected
        << ",\"pq_hole_inserts\":" << work.pq_hole_inserts
        << ",\"pq_append_inserts\":" << work.pq_append_inserts
        << ",\"overlay_peak_bytes\":" << work.overlay_peak_bytes
        << ",\"overlay_peak_pq_bytes\":" << work.overlay_peak_pq_bytes;
#ifdef HVS_PROFILE_PHASES
    out << ",\"phase_ns\":[";
    for (unsigned i = 0; i < 7; ++i)
      out << (i ? "," : "") << work.phase_ns[i];
    out << "],\"reprune_ns\":" << work.reprune_ns << ",\"insert_flush_ns\":" << work.insert_flush_ns
        << ",\"consolidate_plan_ns\":" << work.consolidate_plan_ns
        << ",\"consolidate_prune_ns\":" << work.consolidate_prune_ns
        << ",\"consolidate_write_ns\":" << work.consolidate_write_ns
        << ",\"consolidate_repair_wall_ns\":" << work.consolidate_repair_wall_ns
        << ",\"consolidate_entry_ns\":" << work.consolidate_entry_ns << ",\"repair_ns\":[" << work.repair_ns[0] << ','
        << work.repair_ns[1] << ',' << work.repair_ns[2] << ']' << ",\"pq_table_ns\":" << work.pq_table_ns
        << ",\"pq_lookup_ns\":" << work.pq_lookup_ns << ",\"pareto_ns\":" << work.pareto_ns
        << ",\"pq_resident_copy_ns\":" << work.pq_resident_copy_ns << ",\"append_lock_ns\":" << work.append_lock_ns
        << ",\"entry_lock_ns\":" << work.entry_lock_ns << ",\"overlay_lock_ns\":" << work.overlay_lock_ns
        << ",\"reverse_lock_ns\":" << work.reverse_lock_ns << ",\"prefilter_ns\":" << work.prefilter_ns
        << ",\"entry_mean_ns\":" << work.entry_mean_ns << ",\"entry_score_ns\":" << work.entry_score_ns
        << ",\"entry_frontier_ns\":" << work.entry_frontier_ns << ",\"entry_mean_pages\":" << work.entry_mean_pages
        << ",\"entry_mean_io_ns\":" << work.entry_mean_io_ns << ",\"repair_cpu_ns\":" << work.repair_cpu_ns
        << ",\"center_delta_ns\":" << work.center_delta_ns << ",\"center_delta_pages\":" << work.center_delta_pages
        << ",\"insert_center_ns\":" << work.insert_center_ns

        << ",\"repair_interval_samples\":" << work.repair_interval_samples
        << ",\"repair_interval_sample_ns\":" << work.repair_interval_sample_ns
        << ",\"repair_monotonic_begin_ns\":" << work.repair_monotonic_begin_ns
        << ",\"repair_monotonic_end_ns\":" << work.repair_monotonic_end_ns
        << ",\"repair_device_reads\":" << work.repair_device_reads
        << ",\"repair_device_read_sectors\":" << work.repair_device_read_sectors
        << ",\"repair_device_io_ms\":" << work.repair_device_io_ms
        << ",\"repair_incoming_plan_ns\":" << work.repair_incoming_plan_ns
        << ",\"repair_incoming_rows_ns\":" << work.repair_incoming_rows_ns
        << ",\"repair_lock_ns\":" << work.repair_lock_ns << ",\"repair_read_io_ns\":[" << work.repair_read_io_ns[0]
        << ',' << work.repair_read_io_ns[1] << ',' << work.repair_read_io_ns[2] << "],\"repair_prefilter_ns\":["
        << work.repair_prefilter_ns[0] << ',' << work.repair_prefilter_ns[1] << ',' << work.repair_prefilter_ns[2]
        << ']';
    if (work.repair_tier_nodes[0] || work.repair_tier_nodes[1] || work.repair_tier_nodes[2]) {
      out << ",\"repair_tier_nodes\":";
      write_counts(out, work.repair_tier_nodes);
      out << ",\"repair_tiers\":[";
      for (unsigned tier = 0; tier < 3; ++tier) {
        out << (tier ? "," : "") << "{\"distance_pairs\":";
        write_counts(out, work.repair_tier_distances[tier]);
        out << ",\"range_counts\":";
        write_counts(out, work.repair_tier_ranges[tier]);
        out << ",\"steps\":[";
        for (unsigned step = 0; step < 4; ++step) {
          if (step)
            out << ',';
          write_repair_step(out, work.repair_steps[tier][step]);
        }
        out << "]}";
      }
      out << "],\"repair_serial\":[";
      for (unsigned step = 0; step < 3; ++step) {
        if (step)
          out << ',';
        write_repair_step(out, work.repair_serial[step]);
      }
      out << ']';
    }
#endif
  }

  std::array<uint64_t, 11> device_counts(const char *file) {
    std::array<uint64_t, 11> data{};
    if (std::string(file) == "-")
      return data;
    std::ifstream in(file);
    for (auto &value : data)
      ensure(bool(in >> value), "cannot read block-device counters");
    return data;
  }

  void device_delta(std::ostream &out, const std::array<uint64_t, 11> &before, const std::array<uint64_t, 11> &after) {
    out << ",\"device_reads\":" << after[0] - before[0] << ",\"device_read_bytes\":" << 512 * (after[2] - before[2])
        << ",\"device_writes\":" << after[4] - before[4] << ",\"device_write_bytes\":" << 512 * (after[6] - before[6])
        << ",\"device_weighted_io_ms\":" << after[10] - before[10];
  }

  void write_metadata(const std::filesystem::path &path, const DualUpdate &index, bool edge_distances) {
    std::array<uint8_t, page_bytes> meta{};
    const uint32_t head[] = {index.allocated(), index.dim1(), index.dim2(), 40, 2};
    std::memcpy(meta.data(), head, sizeof(head));
    const uint64_t records_per_page = page_bytes / (4 + (edge_distances ? 16 : 8) * 40);
    std::memcpy(meta.data() + 20, &records_per_page, 8);
    const auto entries = index.entries();
    const uint32_t count = entries.size();
    ensure(count && 32 + 4 * count <= page_bytes, "invalid export entries");
    std::memcpy(meta.data() + 28, &count, 4);
    std::memcpy(meta.data() + 32, entries.data(), 4 * count);
    std::ofstream metadata(path, std::ios::binary);
    metadata.write(reinterpret_cast<const char *>(meta.data()), meta.size());
    ensure(bool(metadata), "write export metadata");
  }

  double ssd_query(DualUpdate &index, const std::string &directory, unsigned depth, float seconds, const char *device,
                   std::ostream &report, unsigned batch, const std::string &alpha, unsigned threads,
                   unsigned pq_bytes, unsigned minimum_legal_depth = 0) {
    Matrix<float> x(directory + "/x.bin"), y(directory + "/y.bin");
    Matrix<uint32_t> gt(directory + "/gt-" + alpha + ".bin");
    ensure(x.n == y.n && x.n == gt.n && x.d == index.dim1() && y.d == index.dim2() && gt.d == 10, "SSD query shapes");
    const float weight = std::stof(alpha);
    QueryWork work;
    std::vector<QueryWork> worker_work(threads);
    std::vector<std::exception_ptr> errors(threads);
    std::vector<uint64_t> fingerprints(x.n), returned_tags(size_t(x.n) * 10);
    std::vector<double> latency_us;
    uint64_t hits = 0;
    const auto before = device_counts(device);
    const auto start = std::chrono::steady_clock::now();
    double elapsed;
    do {
      const auto offset = latency_us.size();
      latency_us.resize(offset + x.n);
#pragma omp parallel for if (threads > 1) num_threads(threads) schedule(static) reduction(+ : hits)
      for (unsigned i = 0; i < x.n; ++i) {
        const auto worker = omp_get_thread_num();
        try {
          auto &local = worker_work[worker];
          const auto expanded = local.expanded;
          const auto tick = std::chrono::steady_clock::now();
          const auto results = index.search(x.row(i), y.row(i), weight, 10, depth, depth, local);
          latency_us[offset + i] =
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tick).count();
          ensure(results.size() == 10, "short SSD query result");
          uint64_t hash = (14695981039346656037ULL ^ (local.expanded - expanded)) * 1099511628211ULL;
          size_t rank = 0;
          for (const auto &result : results) {
            returned_tags[size_t(i) * 10 + rank++] = result.tag;
            ensure(!index.deleted(result.id), "SSD query returned deleted ID");
            uint32_t distance_bits;
            std::memcpy(&distance_bits, &result.distance, sizeof(distance_bits));
            hash = (hash ^ result.id) * 1099511628211ULL;
            hash = (hash ^ distance_bits) * 1099511628211ULL;
            hits += std::find(gt.row(i), gt.row(i) + 10, result.tag) != gt.row(i) + 10;
          }
          fingerprints[i] = hash;
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      }
      for (const auto &error : errors)
        if (error)
          std::rethrow_exception(error);
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    } while (elapsed < seconds);
    const auto after = device_counts(device);
    for (const auto &partial : worker_work) {
      work.io.add_insert_worker(partial.io);
      work.expanded += partial.expanded;
    }
    uint64_t fingerprint = 14695981039346656037ULL;
    for (auto hash : fingerprints)
      fingerprint = (fingerprint ^ hash) * 1099511628211ULL;
    std::sort(latency_us.begin(), latency_us.end());
    const auto count = latency_us.size();
    const auto recall = hits / (10. * count);
    report << "{\"phase\":\"query\",\"batch\":" << batch << ",\"alpha\":" << alpha << ",\"L\":" << depth
           << ",\"queries\":" << count << ",\"recall\":" << recall << ",\"seconds\":" << elapsed
           << ",\"qps\":" << count / elapsed << ",\"expanded\":" << double(work.expanded) / count
           << ",\"mean_us\":" << std::accumulate(latency_us.begin(), latency_us.end(), 0.) / count
           << ",\"p99_us\":" << latency_us[(99 * count + 99) / 100 - 1] << ",\"result_hash\":" << fingerprint;
    report << ",\"returned_tags\":[";
    for (size_t i = 0; i < returned_tags.size(); ++i)
      report << (i ? "," : "") << returned_tags[i];
    report << ']';
    if (minimum_legal_depth)
      report << ",\"minimum_legal_depth\":" << minimum_legal_depth;
    stats(report, work.io, pq_bytes);
    device_delta(report, before, after);
    report << "}\n" << std::flush;
    return recall;
  }

  int replay_ssd(int argc, char **argv) {
    ensure(argc >= 11,
           "usage: dram_driver --ssd-replay index angle distances budget rank plan device output minimum_query_seconds "
           "[options]");
    Options options;
    options.dram = false;
    options.acar_angle = std::stoul(argv[3]);
    options.edge_distances = std::stoul(argv[4]);
    options.pq_cache_percent = std::stoul(argv[5]);
    options.pq_hot_ids = argv[6];
    options.update_threads = 1;
    unsigned query_threads = 1;
    unsigned merge_threads = 1;
    unsigned stop_append_percent = 0;
    unsigned refresh_every = 0, refresh_min_stale = 0;
    bool after_checkpoint_query = false;
    bool report_entry_set = false;
    bool report_insert_unreachable = false;
    bool cluster_insert = false;
    bool steady_quality = false;
    std::string map_out, tags_out, center_out, deleted_out, stale_out;
    std::filesystem::path export_dir;
    std::filesystem::path steady_pq_export;
    unsigned shared_percent = 0;
    File cache_file = File::pq;
    for (int i = 11; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--report-delete-indegree") {
        options.report_delete_indegree = true;
        continue;
      }
      if (flag == "--repair-interval-profile") {
        options.repair_interval_profile = true;
        continue;
      }
      if (flag == "--repair-device-profile") {
        ensure(std::string(argv[8]) != "-", "device profile needs block counters");
        options.repair_device_profile = argv[8];
        continue;
      }
      if (flag == "--steady-quality") {
        steady_quality = true;
        continue;
      }
      if (flag == "--report-insert-unreachable") {
        report_insert_unreachable = true;
        continue;
      }
      if (flag == "--uniform-update-simd") {
#ifdef __AVX512F__
        options.uniform_update_simd = true;
        options.insert_simd_exact = options.repair_simd_exact = true;
        continue;
#else
        throw std::runtime_error("common update distance requires AVX-512");
#endif
      }
      if (flag == "--dram") {
        options.dram = true;
        continue;
      }
      if (flag == "--read-only-coordinates") {
        options.read_only_coordinates = true;
        continue;
      }
      if (flag == "--detail-profile") {
        options.detail_profile = true;
        continue;
      }
      if (flag == "--pq-sparse") {
        options.pq_sparse = true;
        continue;
      }
      if (flag == "--scan-live-center") {
        options.scan_live_center = true;
        continue;
      }
      if (flag == "--stop-after-checkpoint-query") {
        after_checkpoint_query = true;
        continue;
      }
      if (flag == "--report-entry-set") {
        report_entry_set = true;
        continue;
      }
      if (flag == "--cluster-insert") {
        cluster_insert = true;
        continue;
      }
      if (flag == "--expanded-only-prefilter") {
        options.expanded_only_prefilter = true;
        continue;
      }
      if (flag == "--repair-usage") {
        options.repair_usage = true;
        continue;
      }
      if (flag == "--repair-pq") {
        options.repair_pq = true;
        options.exact_reprune = false;
        continue;
      }
      if (flag == "--repair-plan-only") {
        options.repair_plan_only = true;
        continue;
      }
      if (flag == "--repair-distance-stats") {
        options.repair_distance_stats = true;
        continue;
      }
      if (flag == "--repair-stage-profile") {
        options.repair_stage_profile = true;
        continue;
      }
      if (flag == "--repair-scalar-exact") {
        options.repair_simd_exact = false;
        continue;
      }
      if (flag == "--repair-batch-writes") {
        options.repair_batch_writes = true;
        continue;
      }
      if (flag == "--repair-entry-reuse") {
        options.repair_entry_reuse = true;
        continue;
      }
      if (flag == "--repair-batch-reads") {
        options.repair_batch_reads = true;
        continue;
      }
      if (flag == "--repair-expand-all-tiers") {
        options.repair_expand_all_tiers = true;
        continue;
      }
      if (flag == "--repair-skip-incoming") {
        options.repair_skip_incoming = true;
        continue;
      }
      if (flag == "--repair-expand-deleted-only") {
        options.repair_expand_deleted_only = true;
        continue;
      }
      if (flag == "--repair-parallel-plan") {
        options.repair_parallel_plan = true;
        continue;
      }
      if (flag == "--insert-batch-writes") {
        options.insert_batch_writes = true;
        continue;
      }
      if (flag == "--insert-simd-exact") {
#ifdef __AVX512F__
        options.insert_simd_exact = true;
        continue;
#else
        throw std::runtime_error("AVX-512 insertion distance is unavailable");
#endif
      }
      if (flag == "--repair-expand-adc") {
        options.repair_expand_adc = true;
        continue;
      }
      if (flag == "--repair-simd-exact") {
#ifdef __AVX512F__
        options.repair_simd_exact = true;
        continue;
#else
        throw std::runtime_error("AVX-512 deletion distance is unavailable in this binary");
#endif
      }
      ensure(i + 1 < argc, "missing replay option value");
      const std::string value = argv[++i];
      if (flag == "--insert-threads") {
        options.update_threads = std::stoul(value);
      } else if (flag == "--query-threads") {
        query_threads = std::stoul(value);
      } else if (flag == "--pq-page-kib") {
        const auto kib = std::stoul(value);
        ensure(kib == 4 || kib == 8, "PQ page must be 4 or 8 KiB");
        options.pq_page_bytes = kib * 1024;
      } else if (flag == "--merge-threads") {
        merge_threads = std::stoul(value);
      } else if (flag == "--stop-on-pq-append-percent") {
        stop_append_percent = std::stoul(value);
        ensure(stop_append_percent > 0 && stop_append_percent <= 100, "invalid PQ append trigger");
      } else if (flag == "--pq-map-out") {
        map_out = value;
      } else if (flag == "--delete-repair") {
        ensure(value == "fresh" || value == "active", "delete repair needs fresh or active");
        options.active_delete = value == "active";
      } else if (flag == "--delete-interval") {
        if (value == "deg") {
          options.delete_interval_angle = 0;
        } else {
          ensure(value.compare(0, 5, "acar:") == 0, "delete interval needs deg or acar:<angle>");
          const auto text = value.substr(5);
          size_t used;
          const auto angle = std::stoul(text, &used);
          ensure(used == text.size() && angle > 0 && angle <= 90, "delete ACAR angle outside (0,90]");
          options.delete_interval_angle = static_cast<unsigned>(angle);
        }
      } else if (flag == "--tags-in") {
        options.initial_tags = value;
      } else if (flag == "--tags-out") {
        tags_out = value;
      } else if (flag == "--center-state") {
        options.center_state = value;
      } else if (flag == "--center-out") {
        center_out = value;
      } else if (flag == "--deleted-in") {
        options.initial_deleted = value;
      } else if (flag == "--deleted-out") {
        deleted_out = value;
      } else if (flag == "--stale-in") {
        options.stale_state = value;
      } else if (flag == "--stale-out") {
        stale_out = value;
      } else if (flag == "--refresh-every") {
        refresh_every = std::stoul(value);
      } else if (flag == "--refresh-min-stale") {
        refresh_min_stale = std::stoul(value);
      } else if (flag == "--max-points") {
        options.max_points = std::stoul(value);
      } else if (flag == "--repair-expand-limit") {
        options.repair_expand_limit = std::stoul(value);
        ensure(options.repair_expand_limit, "invalid expansion candidate limit");
      } else if (flag == "--delete-prefilter") {
        options.delete_prefilter = std::stoul(value);
        ensure(options.delete_prefilter >= options.degree && !options.edge_distances, "invalid deletion prefilter");
      } else if (flag == "--repair-block-mib") {
        options.repair_block_mib = std::stoul(value);
        ensure(options.repair_block_mib, "invalid repair block budget");
      } else if (flag == "--repair-coordinate-trace") {
        options.repair_coordinate_trace = value;
      } else if (flag == "--repair-mixed") {
        ensure(value == "adc" || value == "pairs",
               "invalid mixed repair geometry");
        options.repair_mixed = value == "adc" ? 1 : 2;
      } else if (flag == "--update-cache-mib") {
        options.update_cache_mib = std::stoul(value);
        ensure(options.update_cache_mib == 2 || options.update_cache_mib == 8,
               "invalid update cache budget");
      } else if (flag == "--deferred-backlinks") {
        options.deferred_backlinks = std::stoul(value);
        ensure(options.deferred_backlinks >= 1 &&
                   options.deferred_backlinks <= 3,
               "invalid backlink refresh mode");
      } else if (flag == "--l-ins") {
        options.L_ins = std::stoul(value);
      } else if (flag == "--pq-order") {
        options.pq_order = value;
      } else if (flag == "--dram-export") {
        export_dir = value;
        options.dram = true;
      } else if (flag == "--steady-pq-export") {
        steady_pq_export = value;
      } else if (flag == "--pq-cache" || flag == "--coordinate-cache") {
        ensure(!shared_percent, "choose one shared read cache");
        shared_percent = std::stoul(value);
        cache_file = flag == "--pq-cache" ? File::pq : File::coordinates;
        ensure(shared_percent > 0 && shared_percent <= 100, "invalid shared cache budget");
      } else {
        ensure(false, "unknown replay option");
      }
    }
    ensure(!shared_percent || (!options.dram && options.pq_cache_percent == 0), "incompatible replay cache modes");
    ensure(!stop_append_percent || (options.pq_sparse && !map_out.empty() && !tags_out.empty()),
           "PQ append threshold requires sparse positions and exported maps");
    ensure((!refresh_every && !refresh_min_stale) ||
               (refresh_every && refresh_min_stale &&
                refresh_min_stale <= options.degree &&
                options.deferred_backlinks == 1),
           "periodic refresh needs a valid cadence and deferred edges");
    ensure(options.update_threads >= 1 && options.update_threads <= 32, "insert threads must be in [1, 32]");
    ensure(query_threads >= 1 && query_threads <= 32, "query threads must be in [1, 32]");
    ensure(merge_threads >= 1 && merge_threads <= 32, "merge threads must be in [1, 32]");
    std::ifstream plan(argv[7]);
    const char *device = argv[8];
    std::ofstream report(argv[9]);
    const float seconds = std::stof(argv[10]);
    ensure(bool(plan) && bool(report) && seconds >= 0.f, "invalid SSD input plan");
    ensure(!steady_quality || (options.dram && options.report_delete_indegree && std::string(device) == "-" &&
                                seconds == 0.f && !options.pq_cache_percent),
           "steady quality requires uncached DRAM and observation-only deletion");
    ensure(steady_pq_export.empty() || steady_quality, "steady PQ export requires steady quality replay");
    DualUpdate index(argv[2], options);
    unsigned batch;
    bool triggered = false;
    unsigned pending_query = 0;
    std::string op, first, second;
    while (plan >> batch >> op >> first >> second) {
      ensure(!pending_query || (op == "query" && batch == pending_query), "expected the triggered batch's query");
      if (steady_quality && op == "audit") {
        const bool incoming = options.uses_active_delete() && !options.repair_skip_incoming;
        uint64_t unreachable = 0, stale = 0, edges = 0, live = 0, zero = 0, interval_width = 0;
        audit(index, false, &unreachable, nullptr, nullptr, &stale, &edges, incoming, &live, &zero, &interval_width);
        ensure(live == std::stoul(first) && second == "-", "checkpoint live count disagrees with trace");
        report << "{\"phase\":\"quality_audit\",\"batch\":" << batch << ",\"live\":" << live
               << ",\"allocated\":" << index.allocated() << ",\"unreachable_live\":" << unreachable
               << ",\"zero_indegree_live\":" << zero << ",\"stale_edges\":" << stale << ",\"edges\":" << edges
               << ",\"interval_width_sum\":" << interval_width
               << ",\"incoming_checked\":" << (incoming ? "true" : "false") << "}\n" << std::flush;
        continue;
      }
      if (steady_quality && op == "repack") {
        ensure(first == "-" && second == "-", "unexpected DRAM repack arguments");
        const auto start = std::chrono::steady_clock::now();
        index.repack_dram_pq();
        report << "{\"phase\":\"repack\",\"batch\":" << batch << ",\"seconds\":"
               << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
               << "}\n" << std::flush;
        continue;
      }
      if (steady_quality && op == "query95") {
        const unsigned depths[] = {10,16,24,32,48,64,80,96,100,128,160,200,256,384,512,768,1024,1536,2048,3072,4096};
        const unsigned minimum = std::max<unsigned>(10, index.entries().size());
        const auto query95 = [&](unsigned depth) {
          return ssd_query(index, first, depth, seconds, device, report, batch, second, query_threads,
                           options.pq_page_bytes, minimum) >= .95;
        };
        if (!query95(minimum))
          for (unsigned depth : depths)
            if (depth > minimum && query95(depth))
              break;
        continue;
      }
      if (op == "query") {
        std::string alpha;
        ensure(bool(plan >> alpha), "missing query weight");
        ssd_query(index, first, std::stoul(second), seconds, device, report, batch, alpha, query_threads,
                  options.pq_page_bytes);
        if (pending_query) {
          pending_query = 0;
          break;
        }
        continue;
      }
      if (op == "probe") {
        const Matrix<float> x(first), y(second);
        ensure(x.n == y.n && x.d == index.dim1() && y.d == index.dim2(), "candidate probe shapes");
        IOStats probe;
        uint64_t fingerprint = 14695981039346656037ULL;
        for (uint32_t i = 0; i < x.n; ++i)
          fingerprint = (fingerprint ^ index.probe_candidates(x.row(i), y.row(i), probe)) * 1099511628211ULL;
        report << "{\"phase\":\"probe\",\"batch\":" << batch << ",\"points\":" << x.n
               << ",\"result_hash\":" << fingerprint;
        stats(report, probe, options.pq_page_bytes);
        report << "}\n" << std::flush;
        continue;
      }
      if (op == "refresh") {
        ensure(second == "-", "refresh plan needs a threshold and '-'");
        IOStats work;
        const auto prior = steady_quality ? index.indegree_snapshot() : std::vector<uint32_t>{};
        const auto threshold = std::stoul(first);
        ensure(threshold > 0 && threshold <= options.degree, "invalid explicit refresh threshold");
        index.refresh_intervals(work, options.update_threads, static_cast<unsigned>(threshold));
        uint64_t stale = 0, edges = 0;
        uint64_t introduced = 0;
        const auto historical_zero = audit(index, !steady_quality, nullptr, steady_quality ? &prior : nullptr,
                                           steady_quality ? &introduced : nullptr, &stale, &edges);
        ensure(!steady_quality || !introduced, "refresh caused a new zero indegree");
        const auto zero = steady_quality ? introduced : historical_zero;
        report << "{\"phase\":\"refresh\",\"batch\":" << batch << ",\"threshold\":" << threshold
               << ",\"new_zero_indegree\":" << zero << ",\"stale_edges\":" << stale << ",\"total_edges\":" << edges;
        stats(report, work, options.pq_page_bytes);
        report << "}\n" << std::flush;
        continue;
      }
      std::unique_ptr<Matrix<float>> x, y;
      std::unique_ptr<Matrix<uint32_t>> deleted;
      if (op == "insert") {
        x = std::make_unique<Matrix<float>>(first);
        y = std::make_unique<Matrix<float>>(second);
        ensure(x->n == y->n && x->d == index.dim1() && y->d == index.dim2(), "SSD insertion shapes");
      } else {
        ensure(op == "delete", "unknown SSD operation");
        deleted = std::make_unique<Matrix<uint32_t>>(first);
        ensure(deleted->d == 1, "SSD deletion shapes");
      }
      if (options.repair_plan_only) {
        ensure(!x && batch == 1,
               "repair estimate needs one deletion operation");
        for (auto id : deleted->data)
          ensure(index.erase(id), "could not mark simulated deletion");
        IOStats estimate;
        index.consolidate(estimate, merge_threads);
        report << "{\"phase\":\"repair_estimate\",\"points\":" << deleted->n
               << ",\"repair_nodes\":" << estimate.repair_nodes
               << ",\"repair_multi_affected\":"
               << estimate.repair_multi_affected
               << ",\"repair_deleted_edges\":" << estimate.repair_deleted_edges
               << ",\"repair_pq_pages\":" << estimate.repair_pq_pages
               << ",\"repair_pq_codes\":" << estimate.repair_pq_codes
               << ",\"repair_coordinate_pages\":"
               << estimate.repair_coordinate_pages
               << ",\"merge_threads\":" << estimate.consolidate_threads
               << "}\n";
        std::string extra;
        ensure(!(plan >> extra) && plan.eof() && bool(report),
               "repair estimate accepts one batch");
        return 0;
      }
      const auto prior_counts = x && !steady_quality ? std::vector<uint32_t>{} : index.indegree_snapshot();
      IOStats preload;
      uint64_t shared_bytes = 0;
      double preload_seconds = 0;
      if (shared_percent) {
        ensure(x ? cache_file == File::pq : cache_file == File::coordinates, "cache does not match operation");
        const auto start = std::chrono::steady_clock::now();
        shared_bytes = index.begin_read_cache(cache_file, shared_percent, preload);
        preload_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      }
      const auto before = device_counts(device);
      rusage cpu_before{};
      ensure(getrusage(RUSAGE_SELF, &cpu_before) == 0, "process CPU counters");
      IOStats update;
      update.detail_profile = options.detail_profile;
      const auto start = std::chrono::steady_clock::now();
      uint64_t mark_ns = 0;
      uint32_t count;
      ClusterOrder grouped;
      if (x) {
        count = x->n;
        if (cluster_insert)
          grouped = make_cluster_order(x->data.data(), y->data.data(), count,
                                       x->d, y->d, options.update_threads);
        index.insert_batch(
            x->data.data(), y->data.data(), count, index.allocated(), update,
            options.update_threads, grouped.ids, grouped.lanes,
            refresh_every && batch % refresh_every == 0 ? refresh_min_stale
                                                        : 0);
      } else {
        count = deleted->n;
        for (auto id : deleted->data)
          ensure(index.erase(id), "could not mark SSD deletion");
        mark_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        index.consolidate(update, merge_threads);
      }
      const auto end = std::chrono::steady_clock::now();
      const auto elapsed = std::chrono::duration<double>(end - start).count();
      const auto after = device_counts(device);
      rusage usage{};
      ensure(getrusage(RUSAGE_SELF, &usage) == 0, "process memory counters");
      auto cpu_us = [](const rusage &r) {
        return 1000000ULL * (r.ru_utime.tv_sec + r.ru_stime.tv_sec) + r.ru_utime.tv_usec + r.ru_stime.tv_usec;
      };
      if (shared_bytes)
        index.end_read_cache();
      report << "{\"phase\":\"" << op << "\",\"batch\":" << batch << ",\"points\":" << count
             << ",\"seconds\":" << elapsed << ",\"points_per_s\":" << count / elapsed
             << ",\"update_cpu_us\":" << cpu_us(usage) - cpu_us(cpu_before)
             << ",\"uniform_update_simd\":" << (options.uniform_update_simd ? "true" : "false")
             << ",\"peak_rss_kib_process\":" << usage.ru_maxrss;
      if (x)
        report << ",\"insert_threads\":" << update.insert_threads
               << ",\"kmeans_ns\":" << grouped.kmeans_ns
               << ",\"sort_ns\":" << grouped.sorting_ns
               << ",\"update_cache_mib_per_worker\":"
               << options.update_cache_mib
               << ",\"page_lock_wait_ns\":" << update.page_lock_wait_ns
               << ",\"optimistic_retries\":" << update.optimistic_retries
               << ",\"insert_simd_exact\":" << (options.insert_simd_exact ? "true" : "false")
               << ",\"insert_batch_writes\":" << (options.insert_batch_writes ? "true" : "false")
               << ",\"degree_reservation_retries\":"
               << update.degree_reservation_retries;
      else
        report << ",\"merge_threads\":" << update.consolidate_threads << ",\"mark_ns\":" << mark_ns
               << ",\"repair_simd_exact\":" << (options.repair_simd_exact ? "true" : "false");
      if (options.detail_profile)
        report << ",\"update_start_ns\":"
               << std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()
               << ",\"update_end_ns\":"
               << std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
      report << ",\"shared_cache_bytes\":" << shared_bytes << ",\"shared_cache_hits\":" << update.shared_cache_hits
             << ",\"shared_cache_misses\":" << update.shared_cache_misses << ",\"preload_seconds\":" << preload_seconds
             << ",\"preload_pages\":" << preload.read_pages[static_cast<unsigned>(cache_file)];
      stats(report, update, options.pq_page_bytes);
      device_delta(report, before, after);
      report << "}\n" << std::flush;
      if (steady_quality) {
        const auto after_counts = index.indegree_snapshot();
        uint64_t newly_zero = 0;
        for (uint32_t id = 0; id < after_counts.size(); ++id)
          newly_zero += !index.deleted(id) && !after_counts[id] &&
                        (id >= prior_counts.size() || prior_counts[id] > 0);
        report << "{\"phase\":\"zero_delta\",\"op\":\"" << op << "\",\"batch\":" << batch
               << ",\"new_zero_indegree\":" << newly_zero << "}\n" << std::flush;
        ensure(!x || !newly_zero, "insertion caused a new zero indegree");
        continue;
      }
      uint64_t unreachable = 0, newly_zero = 0;
      uint64_t stale = 0, total_edges = 0;
      const auto zero =
          audit(index, x || !options.report_delete_indegree,
                x && !report_insert_unreachable ? nullptr : &unreachable, x ? nullptr : &prior_counts,
                x ? nullptr : &newly_zero,
                options.deferred_backlinks ? &stale : nullptr,
                options.deferred_backlinks ? &total_edges : nullptr);
      report << "{\"phase\":\"audit\",\"batch\":" << batch << ",\"new_zero_indegree\":" << (x ? zero : newly_zero);
      if (options.deferred_backlinks)
        report << ",\"stale_edges\":" << stale
               << ",\"total_edges\":" << total_edges;
      if (!x)
        report << ",\"unreachable_live\":" << unreachable << ",\"zero_indegree_regressions\":" << zero;
      else if (report_insert_unreachable)
        report << ",\"unreachable_live\":" << unreachable;
      if (report_entry_set) {
        report << ",\"entry_ids\":[";
        const auto ids = index.entries();
        for (size_t i = 0; i < ids.size(); ++i)
          report << (i ? "," : "") << ids[i];
        report << ']';
      }
      report << "}\n" << std::flush;
      if (stop_append_percent && x && 100 * update.pq_append_inserts > uint64_t(count) * stop_append_percent) {
        report << "{\"phase\":\"repack_trigger\",\"batch\":" << batch
               << ",\"append_points\":" << update.pq_append_inserts << "}\n"
               << std::flush;
        triggered = true;
        if (after_checkpoint_query) {
          pending_query = batch;
          continue;
        }
        break;
      }
    }
    ensure(!pending_query && (plan.eof() || triggered) && bool(report), "SSD replay plan or output failed");
    write_metadata(std::string(argv[9]) + ".meta", index, options.edge_distances);
    if (!map_out.empty())
      index.export_pq_positions(map_out);
    if (!tags_out.empty())
      index.export_tags(tags_out);
    if (!center_out.empty())
      index.export_center(center_out);
    if (!deleted_out.empty())
      index.export_deleted(deleted_out);
    if (!stale_out.empty())
      index.export_stale(stale_out);
    if (!steady_pq_export.empty()) {
      ensure(std::filesystem::create_directory(steady_pq_export), "steady PQ export directory already exists");
      index.export_image(File::pq, (steady_pq_export / "pq.pages").string());
      index.export_pq_positions((steady_pq_export / "positions.u32").string());
      index.export_tags((steady_pq_export / "tags.u64").string());
    }
    if (!export_dir.empty()) {
      ensure(std::filesystem::create_directory(export_dir), "DRAM export directory already exists");
      index.export_image(File::topology, (export_dir / "graph.pages").string());
      index.export_image(File::coordinates, (export_dir / "coordinates.pages").string());
      index.export_image(File::pq, (export_dir / "pq.pages").string());
      write_metadata(export_dir / "index.meta", index, options.edge_distances);
    }
    return 0;
  }

  int diagnose_deletion(int argc, char **argv) {
    ensure(argc == 4, "usage: dram_driver --diagnose-deletion index deletion_ids");
    Options options;
    options.report_delete_indegree = true;
    DualUpdate index(argv[2], options);
    const Matrix<uint32_t> ids(argv[3]);
    ensure(ids.d == 1, "deletion IDs must have one column");
    uint64_t initial_unreachable = 0, final_unreachable = 0;
    audit(index, true, &initial_unreachable);
    for (auto id : ids.data)
      ensure(index.erase(id), "could not mark diagnostic deletion");
    IOStats update;
    index.consolidate(update);
    const auto zero = audit(index, false, &final_unreachable);
    std::cout << "{\"deleted\":" << ids.n << ",\"initial_unreachable_live\":" << initial_unreachable
              << ",\"new_zero_indegree\":" << zero << ",\"unreachable_live\":" << final_unreachable
              << ",\"entry_count\":" << index.entries().size() << "}\n";
    return 0;
  }

  int run(int argc, char **argv) {
    ensure(argc == 15 || argc == 16 || argc == 20,
           "usage: dram_driver index angle distances budget rank operation op-x/id op-y query-dir L out frequency "
           "n-threads beam-gate");
    Options options;
    options.acar_angle = std::stoul(argv[2]);
    options.edge_distances = std::stoul(argv[3]);
    options.pq_cache_percent = std::stoul(argv[4]);
    options.pq_hot_ids = argv[5];
    const std::string op = argv[6], directory = argv[9], freq_path = argv[12];
    options.update_threads = std::stoul(argv[13]);
    std::istringstream depths_arg(argv[10]);
    std::vector<unsigned> depths;
    for (std::string token; std::getline(depths_arg, token, ',');)
      depths.push_back(std::stoul(token));
    ensure(!depths.empty(), "missing L values");
    const bool run_gate = std::stoul(argv[14]) != 0;
    InsertionDiagnosis diagnosis;
#ifdef HVS_ACTIVE_DIAGNOSIS
    std::ofstream trace;
    std::unique_ptr<Matrix<float>> base_x, base_y;
    if (argc == 20) {
      ensure(op == "insert" && options.update_threads == 1 && run_gate,
             "diagnosis requires audited single-thread insertion");
      const std::string mode = argv[16];
      diagnosis.previous_reverse = true;
      options.insertion_diagnosis = &diagnosis;
      if (mode == "same-candidates" || mode == "original-count") {
        std::ifstream native(argv[17]);
        ensure(bool(native), "open original candidate trace");
        std::string line;
        for (uint32_t id = 5000; std::getline(native, line); ++id) {
          std::istringstream row(line);
          uint32_t source, depth, count;
          ensure(bool(row >> source >> depth >> count) && source == id && depth == options.L_ins && count >= depth &&
                     count <= 6000,
                 "native candidate trace header");
          std::vector<uint32_t> candidates(count);
          for (auto &v : candidates) {
            float ex, ey;
            ensure(bool(row >> v >> ex >> ey) && v < source, "native candidate trace row");
          }
          diagnosis.original_candidates.push_back(std::move(candidates));
        }
        ensure(diagnosis.original_candidates.size() == 1000, "native candidate trace length");
        if (mode == "same-candidates") {
          diagnosis.replay_original_candidates = true;
          trace.open(std::string(argv[11]) + ".prune.txt");
          ensure(bool(trace), "open migrated pruning trace");
          diagnosis.new_edge_trace = &trace;
        }
      } else if (mode == "exact-search") {
        diagnosis.exact_candidates = true;
      } else if (mode == "count-100" || mode == "count-200") {
        options.C_ins = std::stoul(mode.substr(6));
      } else if (mode == "default") {
        options.C_ins = 100;
      } else if (mode == "no-guard") {
        diagnosis.protect_indegree = false;
      } else if (mode == "original-reverse") {
        base_x = std::make_unique<Matrix<float>>(argv[18]);
        base_y = std::make_unique<Matrix<float>>(argv[19]);
        ensure(base_x->n == base_y->n && base_x->d == 512 && base_y->d == 512, "original reverse coordinates");
        diagnosis.original_reverse_prune = [&](uint32_t source, const std::vector<uint32_t> &ids) {
          std::vector<Edge> result;
          for (auto &edge : active_original::reverse_prune(source, ids, base_x->data.data(), base_y->data.data(),
                                                           base_x->d, base_y->d, options.degree, options.acar_angle))
            result.push_back({edge.id, merge_two(edge.ranges), edge.distance});
          return result;
        };
      } else {
        ensure(false, "unknown insertion diagnosis");
      }
    }
#else
    ensure(argc != 20, "original ACTIVE diagnostics are not linked");
#endif
    DualUpdate index(argv[1], options);
    IOStats update;
    uint64_t operations = 0;
    const auto begin = std::chrono::steady_clock::now();
    if (op == "insert") {
      Matrix<float> x(argv[7]), y(argv[8]);
      ensure(x.n == y.n && x.d == index.dim1() && y.d == index.dim2(), "insert input dimensions");
      operations = x.n;
      index.insert_batch(x.data.data(), y.data.data(), x.n, index.initial_points(), update);
    } else if (op == "delete") {
      Matrix<uint32_t> ids(argv[7]);
      ensure(ids.d == 1, "unexpected deletion trace size");
      operations = ids.n;
      for (auto id : ids.data)
        ensure(index.erase(id), "could not mark requested deletion");
      index.consolidate(update);
    } else {
      ensure(op == "static", "unknown test operation");
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const uint64_t zero = run_gate ? audit(index, diagnosis.protect_indegree) : 0;
    if (argc >= 16) {
      const std::filesystem::path folder(argv[15]);
      ensure(std::filesystem::create_directory(folder), "export directory already exists");
      const auto path = [&](const char *name) { return (folder / name).string(); };
      index.export_image(File::topology, path("graph.pages"));
      index.export_image(File::coordinates, path("coordinates.pages"));
      index.export_image(File::pq, path("pq.pages"));
      write_metadata(path("index.meta"), index, options.edge_distances);
    }
    std::ofstream out(argv[11]);
    out << std::setprecision(16) << "{\"operation\":\"" << op << "\",\"points\":" << operations
        << ",\"elapsed_s\":" << elapsed << ",\"final_allocated\":" << index.allocated()
        << ",\"new_zero_indegree\":" << zero << ",\"update\":{\"operations\":" << operations;
    stats(out, update);
    const auto degree = index.degree_counters();
    out << ",\"candidate_inputs\":" << update.candidate_inputs
        << ",\"candidate_search_nodes\":" << update.candidate_search_nodes
        << ",\"candidate_search_coordinate_reads\":" << update.candidate_search_coordinate_reads
        << ",\"candidate_search_coordinate_overlay\":" << update.candidate_search_coordinate_overlay
        << ",\"protected_edges\":" << degree.protected_edges << ",\"backlink_reprunes\":" << degree.reverse_reprunes;
    out << "},\"query\":[";
    Matrix<float> x(directory + "/x.bin"), y(directory + "/y.bin");
    ensure(x.n == y.n && x.d == index.dim1() && y.d == index.dim2(), "query input dimensions");
    std::vector<uint64_t> frequency(freq_path == "-" ? 0 : index.allocated());
    bool first = true;
    for (const std::string weight : {"0.1", "0.3", "0.5", "0.7", "0.9"}) {
      Matrix<uint32_t> gt(directory + "/gt-" + weight + ".bin");
      ensure(gt.n == x.n && gt.d == 10, "truth shape");
      for (unsigned L : depths) {
        QueryWork work;
        if (!frequency.empty())
          work.tuning_pq_frequency = &frequency;
        uint64_t hits = 0;
        uint64_t result_hash = 14695981039346656037ULL;
        const auto hash = [&](uint64_t value) { result_hash = (result_hash ^ value) * 1099511628211ULL; };
        for (unsigned i = 0; i < x.n; ++i) {
          const auto expanded_before = work.expanded;
          auto answers = index.search(x.row(i), y.row(i), std::stof(weight), 10, L, L, work);
          ensure(answers.size() == 10, "short result");
          hash(work.expanded - expanded_before);
          for (const auto &answer : answers) {
            ensure(!index.deleted(answer.id), "deleted result returned");
            hits += std::find(gt.row(i), gt.row(i) + 10, answer.id) != gt.row(i) + 10;
            uint32_t distance_bits;
            std::memcpy(&distance_bits, &answer.distance, sizeof(distance_bits));
            hash(answer.id);
            hash(distance_bits);
          }
        }
        out << (first ? "" : ",") << "{\"alpha\":" << weight << ",\"L\":" << L << ",\"recall\":" << hits / (10.0 * x.n)
            << ",\"expanded\":" << double(work.expanded) / x.n << ",\"result_hash\":\"" << std::hex << result_hash
            << std::dec << '"';
        stats(out, work.io);
        out << '}';
        first = false;
      }
    }
    out << "]}\n";
    out.close();
    ensure(bool(out), "write validation output");
    if (!frequency.empty()) {
      std::vector<uint32_t> order(index.allocated());
      for (uint32_t i = 0; i < order.size(); ++i)
        order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return frequency[a] > frequency[b]; });
      std::ofstream ranking(freq_path, std::ios::binary);
      ranking.write(reinterpret_cast<const char *>(order.data()), order.size() * sizeof(uint32_t));
      ensure(bool(ranking), "write tuning frequency ranking");
    }
    return 0;
  }
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--ssd-replay")
      return replay_ssd(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "--diagnose-deletion")
      return diagnose_deletion(argc, argv);
    return run(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
