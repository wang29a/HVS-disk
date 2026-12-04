#include "../implementation/dual_update.h"
#include "thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace hvs_update;
using namespace hvs_update::concurrent;
namespace fs = std::filesystem;

namespace {

  void check(bool ok, const std::string &what) {
    if (!ok)
      throw std::runtime_error("GATE FAILED: " + what);
  }

  template<typename T>
  struct Matrix {
    uint32_t n = 0, d = 0;
    std::vector<T> data;
    explicit Matrix(const std::string &path) {
      std::ifstream in(path, std::ios::binary);
      in.read(reinterpret_cast<char *>(&n), sizeof(n));
      in.read(reinterpret_cast<char *>(&d), sizeof(d));
      check(n && d && bool(in), "read matrix header: " + path);
      data.resize(size_t(n) * d);
      in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
      check(bool(in) && in.peek() == EOF, "read matrix body: " + path);
    }
    const T *row(size_t i) const {
      return data.data() + i * d;
    }
  };

  float exact_l2(const float *a, const float *b, unsigned d) {
    double s = 0.0;
    for (unsigned i = 0; i < d; ++i) {
      double diff = double(a[i]) - double(b[i]);
      s += diff * diff;
    }
    return float(std::sqrt(s));
  }

  float dual_exact_distance(const float *qx, const float *qy, const float *px, const float *py, unsigned d1,
                            unsigned d2, float alpha) {
    return alpha * exact_l2(qx, px, d1) + (1.f - alpha) * exact_l2(qy, py, d2);
  }

  void copy_fixture(const fs::path &src_dir, const fs::path &dst_dir) {
    fs::remove_all(dst_dir);
    fs::create_directories(dst_dir);
    for (const auto &entry : fs::directory_iterator(src_dir)) {
      if (entry.is_regular_file())
        fs::copy_file(entry.path(), dst_dir / entry.path().filename(), fs::copy_options::overwrite_existing);
    }
  }

  uint64_t fnv1a_bytes(const void *data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < len; ++i)
      h = (h ^ p[i]) * 1099511628211ULL;
    return h;
  }

  uint64_t fnv1a_file(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "open file for hash: " + path.string());
    uint64_t h = 14695981039346656037ULL;
    std::vector<char> buf(1 << 20);
    while (in) {
      in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
      const auto got = in.gcount();
      if (got > 0)
        h = fnv1a_bytes(buf.data(), static_cast<size_t>(got), h);
    }
    return h;
  }

  // Full edge-by-edge structural + indegree + incoming-table + coordinate audit.
  struct AuditSummary {
    uint64_t edges = 0;
    uint64_t new_zero_indegree = 0;
    uint64_t unreachable = 0;
  };

  AuditSummary full_audit(DualUpdate &index, bool check_incoming, bool forbid_zero_indegree,
                          const Matrix<float> *init_x = nullptr, const Matrix<float> *init_y = nullptr,
                          const Matrix<float> *ins_x = nullptr, const Matrix<float> *ins_y = nullptr) {
    IOStats ignored;
    const auto graph = index.audit_topology(ignored);
    const auto history = index.positive_indegree_history();
    const uint32_t n = index.allocated();
    std::vector<uint32_t> indeg(n, 0);
    AuditSummary summary;

    for (uint32_t id = 0; id < n; ++id) {
      check(index.committed(id), "uncommitted node " + std::to_string(id) + " after batch");
      const auto &row = graph[id];
      summary.edges += row.size();
      check(!index.consolidated(id) || row.empty(), "consolidated node has outgoing edges");
      std::unordered_set<uint32_t> uniq;
      for (uint32_t target : row) {
        check(target < n && target != id && !index.consolidated(target) && uniq.insert(target).second,
              "invalid graph edge " + std::to_string(id) + " -> " + std::to_string(target));
        ++indeg[target];
      }
      if (!index.deleted(id) && init_x && init_y && ins_x && ins_y) {
        const auto coords = index.copy_coordinates_for_audit(id, ignored);
        const uint64_t t = index.tag(id);
        const float *ex = t < index.initial_points() ? init_x->row(t) : ins_x->row(t - index.initial_points());
        const float *ey = t < index.initial_points() ? init_y->row(t) : ins_y->row(t - index.initial_points());
        check(coords.size() == index.dim1() + index.dim2(), "coordinate dimension mismatch");
        check(std::memcmp(coords.data(), ex, index.dim1() * sizeof(float)) == 0 &&
                  std::memcmp(coords.data() + index.dim1(), ey, index.dim2() * sizeof(float)) == 0,
              "coordinate corruption on node " + std::to_string(id) + " tag=" + std::to_string(t));
      }
    }
    check(indeg == index.indegree_snapshot(), "indegree ledger mismatch");
    if (check_incoming)
      index.audit_incoming(graph);

    for (uint32_t id = 0; id < n; ++id) {
      if (!index.deleted(id) && (id >= index.initial_points() || index.tag(id) >= index.initial_points() || history[id]) &&
          indeg[id] == 0)
        ++summary.new_zero_indegree;
    }
    if (forbid_zero_indegree)
      check(summary.new_zero_indegree == 0,
            "unexpected new zero indegree: " + std::to_string(summary.new_zero_indegree));

    std::vector<uint8_t> reached(n, 0);
    std::vector<uint32_t> queue;
    queue.reserve(n);
    auto visit = [&](uint32_t id) {
      if (id < n && !reached[id] && !index.deleted(id)) {
        reached[id] = 1;
        queue.push_back(id);
      }
    };
    for (uint32_t entry : index.entries())
      visit(entry);
    for (size_t i = 0; i < queue.size(); ++i)
      for (uint32_t target : graph[queue[i]])
        visit(target);
    for (uint32_t id = 0; id < n; ++id)
      if (!index.deleted(id) && !reached[id])
        ++summary.unreachable;
    return summary;
  }

  Options base_options(bool dram, bool concurrent_query, unsigned acar_angle) {
    Options opt;
    opt.max_points = 7000;
    opt.L_ins = 100;
    opt.C_ins = 100;
    opt.degree = 40;
    opt.update_threads = 4;
    opt.exact_reprune = true;
    opt.dram = dram;
    opt.concurrent_query = concurrent_query;
    opt.acar_angle = acar_angle;
    opt.report_delete_indegree = true;
    opt.pq_page_bytes = 4096;
    return opt;
  }

  // Gate 1: Deterministically paused search interleaved with same-page insertion
  // + staged (unflushed) coordinate page visibility verification.
  void run_gate1(const fs::path &fixture_compact, const fs::path &work_root, const Matrix<float> &init_x,
                 const Matrix<float> &init_y, const Matrix<float> &ins_x, const Matrix<float> &ins_y,
                 const Matrix<float> &qx, const Matrix<float> &qy, bool dram, LockWaitStats &telemetry) {
    const fs::path dir = work_root / (dram ? "gate1-dram" : "gate1-pmem");
    copy_fixture(fixture_compact, dir);
    DualUpdate index(dir.string(), base_options(dram, true, 10));

    // Part A: Insert 10 points in a batch; pause BEFORE commit of ID 5000 to verify
    // uncommitted invisibility, then pause AFTER commit (still before flush_batch!)
    // to verify unflushed staged coordinate, PQ, and topology visibility.
    std::promise<void> at_before_commit, release_before_commit;
    std::promise<void> at_after_commit, release_after_commit;
    auto wait_before_release = release_before_commit.get_future().share();
    auto wait_after_release = release_after_commit.get_future().share();

    ConcurrentHooks hooks;
    hooks.before_point_commit = [&](uint32_t id) {
      if (id == 5000) {
        at_before_commit.set_value();
        wait_before_release.wait();
      }
    };
    hooks.after_point_commit = [&](uint32_t id) {
      if (id == 5000) {
        at_after_commit.set_value();
        wait_after_release.wait();
      }
    };
    index.set_concurrent_hooks(&hooks);

    IOStats batch_io;
    std::exception_ptr insert_err;
    std::thread inserter([&] {
      try {
        AioContextGuard aio;
        LockWaitStats local_locks;
        LockStatsScope scope(&local_locks);
        index.insert_batch(ins_x.data.data(), ins_y.data.data(), 10, 5000, batch_io, 1);
      } catch (...) {
        insert_err = std::current_exception();
      }
    });

    at_before_commit.get_future().wait();
    {
      AioContextGuard aio;
      // Search with exact coordinates of uncommitted point 5000.
      QueryWork w;
      const auto res = index.search(ins_x.row(0), ins_y.row(0), 0.5f, 10, 100, 100, w);
      telemetry.add(w.locks);
      for (const auto &r : res) {
        check(r.id < 5000, "Gate 1: uncommitted point 5000 leaked before publish_point!");
        check(index.committed(r.id), "Gate 1: uncommitted node returned");
      }
    }
    release_before_commit.set_value();

    at_after_commit.get_future().wait();
    {
      AioContextGuard aio;
      // Point 5000 is now committed, but insert_batch has NOT flushed yet!
      // Verify rerank reads the unflushed staged coordinate page and finds ID 5000 at distance ~0.
      QueryWork w;
      const auto res = index.search(ins_x.row(0), ins_y.row(0), 0.5f, 10, 100, 100, w);
      telemetry.add(w.locks);
      check(!res.empty(), "Gate 1: empty search result after commit");
      check(res[0].id == 5000 && res[0].distance < 1e-3f,
            "Gate 1: committed unflushed point 5000 not found or wrong distance=" + std::to_string(res[0].distance));
      check(w.staged_page_hits[static_cast<unsigned>(File::coordinates)] > 0,
            "Gate 1: expected staged coordinate page hit before flush_batch");
    }
    release_after_commit.set_value();
    inserter.join();
    index.set_concurrent_hooks(nullptr);
    if (insert_err)
      std::rethrow_exception(insert_err);

    // Part B: Pause a query right after reading a topology page while concurrent inserts
    // modify nodes on that same topology page and commit new points.
    std::atomic<bool> query_paused_once{false};
    std::promise<void> query_in_flight, resume_query;
    auto wait_resume = resume_query.get_future().share();
    ConcurrentHooks hooks_b;
    hooks_b.on_query_after_topo_page = [&](uint64_t, uint64_t) {
      if (!query_paused_once.exchange(true)) {
        query_in_flight.set_value();
        wait_resume.wait();
      }
    };
    index.set_concurrent_hooks(&hooks_b);

    std::exception_ptr q_err;
    QueryWork paused_work;
    std::vector<QueryResult> paused_res;
    std::thread reader([&] {
      try {
        AioContextGuard aio;
        paused_res = index.search(qx.row(0), qy.row(0), 0.5f, 10, 100, 100, paused_work);
      } catch (...) {
        q_err = std::current_exception();
      }
    });

    query_in_flight.get_future().wait();
    {
      AioContextGuard aio;
      IOStats io2;
      index.insert_batch(ins_x.row(10), ins_y.row(10), 40, 5010, io2, 4);
    }
    resume_query.set_value();
    reader.join();
    index.set_concurrent_hooks(nullptr);
    if (q_err)
      std::rethrow_exception(q_err);
    telemetry.add(paused_work.locks);
    check(paused_res.size() == 10, "Gate 1B: paused query returned fewer than 10 results");
    for (const auto &r : paused_res) {
      check(r.id < index.allocated() && index.committed(r.id), "Gate 1B: invalid or uncommitted ID");
      const float *px = r.tag < 5000 ? init_x.row(r.tag) : ins_x.row(r.tag - 5000);
      const float *py = r.tag < 5000 ? init_y.row(r.tag) : ins_y.row(r.tag - 5000);
      const float expected = dual_exact_distance(qx.row(0), qy.row(0), px, py, init_x.d, init_y.d, 0.5f);
      check(std::abs(r.distance - expected) < 1e-3f,
            "Gate 1B: distance mismatch on id=" + std::to_string(r.id) + " tag=" + std::to_string(r.tag));
    }

    full_audit(index, true, true, &init_x, &init_y, &ins_x, &ins_y);
    std::cout << "[PASS] Gate 1 (" << (dram ? "DRAM" : "PMEM") << "): paused insert + staged coord visibility\n";
  }

  // Gate 2: Interleaved delete consolidation + online PQ repack (both growing and shrinking PQ page map)
  // under concurrent queries across all 5 alphas.
  void run_gate2(const fs::path &fixture_compact, const fs::path &work_root, const Matrix<float> &init_x,
                 const Matrix<float> &init_y, const Matrix<float> &ins_x, const Matrix<float> &ins_y,
                 const Matrix<float> &qx, const Matrix<float> &qy, bool dram, unsigned acar_angle,
                 LockWaitStats &telemetry) {
    const fs::path dir = work_root / (std::string("gate2-") + (dram ? "dram-" : "pmem-") +
                                      (acar_angle ? "g3" : "g1"));
    copy_fixture(fixture_compact, dir);
    DualUpdate index(dir.string(), base_options(dram, true, acar_angle));

    // Insert 100 points first so we have both initial and newly inserted nodes.
    {
      AioContextGuard aio;
      IOStats io;
      index.insert_batch(ins_x.data.data(), ins_y.data.data(), 100, 5000, io, 4);
    }

    const std::array<float, 5> alphas = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
    std::atomic<bool> stop_queries{false};
    std::atomic<uint64_t> total_queries{0};
    std::atomic<uint64_t> min_gen{UINT64_MAX}, max_gen{0};
    std::mutex err_mutex;
    std::exception_ptr first_err;
    std::vector<LockWaitStats> q_locks(4);

    FixedThreadPool query_pool(4);
    std::vector<std::future<void>> q_futures;
    for (unsigned q = 0; q < 4; ++q) {
      q_futures.push_back(query_pool.submit([&, q](unsigned) {
        try {
          size_t iter = 0;
          while (!stop_queries.load(std::memory_order_acquire)) {
            const size_t qi = (q * 37 + iter) % std::min<size_t>(qx.n, 200);
            const float alpha = alphas[(q + iter) % alphas.size()];
            QueryWork w;
            const auto res = index.search(qx.row(qi), qy.row(qi), alpha, 10, 80, 80, w);
            q_locks[q].add(w.locks);
            for (const auto &r : res) {
              check(r.id < index.allocated() && index.committed(r.id), "Gate 2: uncommitted/OOB ID returned");
              check(!index.deleted(r.id), "Gate 2: deleted ID returned to concurrent query");
              const float *px = r.tag < 5000 ? init_x.row(r.tag) : ins_x.row(r.tag - 5000);
              const float *py = r.tag < 5000 ? init_y.row(r.tag) : ins_y.row(r.tag - 5000);
              const float expected = dual_exact_distance(qx.row(qi), qy.row(qi), px, py, init_x.d, init_y.d, alpha);
              check(std::abs(r.distance - expected) < 1e-3f,
                    "Gate 2: corrupted vector distance id=" + std::to_string(r.id) + " tag=" + std::to_string(r.tag) +
                        " got=" + std::to_string(r.distance) + " exp=" + std::to_string(expected));
            }
            uint64_t cur_min = min_gen.load(std::memory_order_relaxed);
            while (w.generation < cur_min && !min_gen.compare_exchange_weak(cur_min, w.generation)) {
            }
            uint64_t cur_max = max_gen.load(std::memory_order_relaxed);
            while (w.generation > cur_max && !max_gen.compare_exchange_weak(cur_max, w.generation)) {
            }
            ++total_queries;
            ++iter;
          }
        } catch (...) {
          std::lock_guard<std::mutex> lock(err_mutex);
          if (!first_err)
            first_err = std::current_exception();
          stop_queries.store(true, std::memory_order_release);
        }
      }));
    }

    // Updater thread runs erase -> consolidate -> repack (grow PQ pages) -> erase -> consolidate -> repack (shrink).
    {
      AioContextGuard aio;
      LockWaitStats upd_locks;
      LockStatsScope scope(&upd_locks);
      const size_t initial_pq_pages = index.published_page_count(File::pq);

      for (uint32_t id = 100; id < 200; ++id)
        check(index.erase(id), "Gate 2: erase batch 1 failed");
      IOStats io;
      index.consolidate(io, 4);

      // Grow PQ page map by 128 trailing slots (+4 pages at 32 codes/page).
      index.repack_pq(io, 128);
      const size_t grown_pq_pages = index.published_page_count(File::pq);
      check(grown_pq_pages > initial_pq_pages, "Gate 2: PQ page map failed to grow on repack");

      for (uint32_t id = 200; id < 300; ++id)
        check(index.erase(id), "Gate 2: erase batch 2 failed");
      index.consolidate(io, 4);

      // Shrink PQ page map back to compact extent.
      index.repack_pq(io, 0);
      const size_t shrunk_pq_pages = index.published_page_count(File::pq);
      check(shrunk_pq_pages < grown_pq_pages, "Gate 2: PQ page map failed to shrink on repack");

      telemetry.add(upd_locks);
    }

    stop_queries.store(true, std::memory_order_release);
    for (auto &f : q_futures)
      f.get();
    query_pool.shutdown();
    if (first_err)
      std::rethrow_exception(first_err);
    for (const auto &ql : q_locks)
      telemetry.add(ql);

    check(total_queries.load() > 20, "Gate 2: too few concurrent queries ran");
    check(max_gen.load() > min_gen.load(), "Gate 2: queries did not span multiple published generations");

    full_audit(index, acar_angle != 0, false, &init_x, &init_y, &ins_x, &ins_y);
    std::cout << "[PASS] Gate 2 (" << (dram ? "DRAM" : "PMEM") << ", " << (acar_angle ? "G3" : "G1")
              << "): interleaved consolidate + PQ repack resize (" << total_queries.load()
              << " queries, gens " << min_gen.load() << ".." << max_gen.load() << ")\n";
  }

  // Gate 4: When concurrent_query == false, single-threaded output and query fingerprints
  // must be byte-for-byte identical to the baseline; also compare 8-thread recall/structure.
  void run_gate4_parity(const fs::path &fixture_compact, const fs::path &work_root, const Matrix<float> &ins_x,
                        const Matrix<float> &ins_y, const Matrix<float> &qx, const Matrix<float> &qy,
                        const std::string &export_summary_path) {
    const fs::path dir = work_root / "gate4-disabled-st";
    copy_fixture(fixture_compact, dir);

    auto opt = base_options(true, false, 10);
    opt.pq_page_bytes = 8192;  // Match default compact fixture PQ page size.
    DualUpdate index(dir.string(), opt);
    IOStats io;
    index.insert_batch(ins_x.data.data(), ins_y.data.data(), 200, 5000, io, 1);
    for (uint32_t id = 0; id < 50; ++id)
      check(index.erase(id), "Gate 4: erase failed");
    index.consolidate(io, 1);

    const fs::path out_dir = work_root / "gate4-disabled-out";
    fs::create_directories(out_dir);
    index.export_image(File::topology, (out_dir / "graph.pages").string());
    index.export_image(File::coordinates, (out_dir / "coordinates.pages").string());
    index.export_image(File::pq, (out_dir / "pq.pages").string());

    uint64_t qhash = 14695981039346656037ULL;
    const std::array<float, 5> alphas = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
    for (float alpha : alphas) {
      for (size_t i = 0; i < 50; ++i) {
        QueryWork w;
        const auto res = index.search(qx.row(i), qy.row(i), alpha, 10, 100, 100, w);
        for (const auto &r : res) {
          qhash = fnv1a_bytes(&r.id, sizeof(r.id), qhash);
          qhash = fnv1a_bytes(&r.distance, sizeof(r.distance), qhash);
        }
      }
    }
    const auto ent = index.entries();
    const uint64_t ent_hash = fnv1a_bytes(ent.data(), ent.size() * sizeof(uint32_t));
    const uint64_t g_hash = fnv1a_file(out_dir / "graph.pages");
    const uint64_t c_hash = fnv1a_file(out_dir / "coordinates.pages");
    const uint64_t p_hash = fnv1a_file(out_dir / "pq.pages");

    std::ofstream out(export_summary_path);
    out << std::hex << "graph=" << g_hash << "\ncoords=" << c_hash << "\npq=" << p_hash
        << "\nentries=" << ent_hash << "\nqueries=" << qhash << "\n";
    out.close();

    // Also run 8-thread concurrent_query=true vs concurrent_query=false structural comparison.
    auto run_mt = [&](bool cq) {
      const fs::path d = work_root / (cq ? "gate4-mt-cq-on" : "gate4-mt-cq-off");
      copy_fixture(fixture_compact, d);
      auto o = base_options(true, cq, 10);
      o.pq_page_bytes = 8192;
      DualUpdate idx(d.string(), o);
      IOStats mio;
      idx.insert_batch(ins_x.data.data(), ins_y.data.data(), 200, 5000, mio, 8);
      return full_audit(idx, true, true);
    };
    const auto on_s = run_mt(true);
    check(on_s.new_zero_indegree == 0, "Gate 4 MT (concurrent=on): non-zero new_zero_indegree");
#ifndef __SANITIZE_THREAD__
    // Legacy concurrent_query=false path uses OpenMP libgomp whose internal futex barrier
    // is uninstrumented by GCC libtsan; verify it under ordinary and ASan builds.
    const auto off_s = run_mt(false);
    check(off_s.new_zero_indegree == 0, "Gate 4 MT (concurrent=off): non-zero new_zero_indegree");
    std::cout << "[PASS] Gate 4 (disabled parity + 8-thread audit): graph=" << std::hex << g_hash
              << " queries=" << qhash << std::dec << " mt_unreachable(off/on)=" << off_s.unreachable << "/"
              << on_s.unreachable << "\n";
#else
    std::cout << "[PASS] Gate 4 (TSan ST parity + 8-thread concurrent=on audit): graph=" << std::hex << g_hash
              << " queries=" << qhash << std::dec << " mt_unreachable(on)=" << on_s.unreachable << "\n";
#endif
  }

  // Gate 5: Prolong an old query across TWO consecutive consolidations (+ PQ repack);
  // verify slot retention while active, slot reclamation after exit, and slot reuse.
  void run_gate5(const fs::path &fixture_compact, const fs::path &work_root, const Matrix<float> &qx,
                 const Matrix<float> &qy, bool dram, LockWaitStats &telemetry) {
    const fs::path dir = work_root / (dram ? "gate5-dram" : "gate5-pmem");
    copy_fixture(fixture_compact, dir);
    DualUpdate index(dir.string(), base_options(dram, true, 10));

    const auto topo_init = index.slot_counts(File::topology);
    const auto pq_init = index.slot_counts(File::pq);
    check(topo_init.live == topo_init.extent && topo_init.reusable == 0, "Gate 5: bad initial topo counts");

    std::promise<void> pinned_gen0, release_gen0;
    auto wait_release = release_gen0.get_future().share();
    std::atomic<bool> pinned_once{false};
    ConcurrentHooks hooks;
    hooks.on_query_pinned = [&](uint64_t gen) {
      if (gen == 0 && !pinned_once.exchange(true)) {
        pinned_gen0.set_value();
        wait_release.wait();
      }
    };
    index.set_concurrent_hooks(&hooks);

    std::exception_ptr q_err;
    QueryWork long_work;
    std::vector<QueryResult> long_res;
    std::atomic<bool> released{false};
    std::thread old_query([&] {
      try {
        AioContextGuard aio;
        long_res = index.search(qx.row(0), qy.row(0), 0.5f, 10, 100, 100, long_work);
      } catch (...) {
        q_err = std::current_exception();
      }
    });
    struct JoinGuard {
      std::promise<void> &rel;
      std::atomic<bool> &done;
      std::thread &th;
      ~JoinGuard() {
        if (!done.exchange(true))
          rel.set_value();
        if (th.joinable())
          th.join();
      }
    } join_guard{release_gen0, released, old_query};

    pinned_gen0.get_future().wait();
    index.set_concurrent_hooks(nullptr);

    AioContextGuard aio;
    IOStats io;
    // First consolidation (gen 0 -> gen 1).
    for (uint32_t id = 0; id < 80; ++id)
      check(index.erase(id), "Gate 5: erase 1");
    index.consolidate(io, 4);
    check(index.current_generation() == 1, "Gate 5: expected gen 1");
    const auto after_c1 = index.slot_counts(File::topology);
    check(after_c1.live > topo_init.live && after_c1.reusable == 0,
          "Gate 5: gen 0 slots were recycled prematurely after consolidate 1");

    // Second consolidation (gen 1 -> gen 2).
    for (uint32_t id = 80; id < 160; ++id)
      check(index.erase(id), "Gate 5: erase 2");
    index.consolidate(io, 4);
    check(index.current_generation() == 2, "Gate 5: expected gen 2");
    const auto after_c2 = index.slot_counts(File::topology);
    check(after_c2.live > topo_init.live,
          "Gate 5: gen 0 slots were not retained across two consolidations");

    // Online PQ repack (gen 2 -> gen 3) while gen 0 query is STILL pinned.
    index.repack_pq(io, 0);
    check(index.current_generation() == 3, "Gate 5: expected gen 3");
    const uint64_t new_pq_pages = index.published_page_count(File::pq);
    const auto pq_while_pinned = index.slot_counts(File::pq);
    check(pq_while_pinned.live == pq_init.live + new_pq_pages && pq_while_pinned.reusable == 0,
          "Gate 5: gen 0 PQ slots were recycled while old query was active (live=" +
              std::to_string(pq_while_pinned.live) + " init=" + std::to_string(pq_init.live) +
              " new=" + std::to_string(new_pq_pages) + ")");

    // Now release the old gen 0 query.
    if (!released.exchange(true))
      release_gen0.set_value();
    old_query.join();
    if (q_err)
      std::rethrow_exception(q_err);
    telemetry.add(long_work.locks);
    check(long_work.generation == 0, "Gate 5: old query generation changed");
    for (const auto &r : long_res)
      check(!index.deleted(r.id), "Gate 5: old query returned a deleted ID");

    // Verify immediate reclamation once the last gen 0 query exited.
    const auto topo_after_exit = index.slot_counts(File::topology);
    const auto pq_after_exit = index.slot_counts(File::pq);
    check(topo_after_exit.live == index.published_page_count(File::topology),
          "Gate 5: topology slots leaked after old query exited");
    check(topo_after_exit.reusable == topo_after_exit.extent - topo_after_exit.live && topo_after_exit.reusable > 0,
          "Gate 5: topology slots not reclaimed into reusable pool");
    check(pq_after_exit.live == new_pq_pages && pq_after_exit.reusable == pq_init.live,
          "Gate 5: PQ slots not reclaimed after old query exited");

    // Third consolidation must reuse reclaimed physical slots instead of growing extent indefinitely.
    const uint64_t extent_before_c3 = topo_after_exit.extent;
    for (uint32_t id = 160; id < 200; ++id)
      check(index.erase(id), "Gate 5: erase 3");
    index.consolidate(io, 4);
    const auto topo_after_c3 = index.slot_counts(File::topology);
    check(topo_after_c3.extent == extent_before_c3,
          "Gate 5: third consolidate grew extent instead of reusing freed slots");

    full_audit(index, true, false);
    std::cout << "[PASS] Gate 5 (" << (dram ? "DRAM" : "PMEM")
              << "): long query across 2 consolidations + repack, slot retention & reuse verified"
              << " (topo extent=" << topo_after_c3.extent << " live=" << topo_after_c3.live
              << " reusable=" << topo_after_c3.reusable << ")\n";
  }

  // Gate 6 (New, Req 1a): Multi-threaded high-conflict insertion (multiple threads writing
  // different nodes on the SAME logical topology, coordinate, and PQ pages concurrently
  // while concurrent queries run) followed by full edge-by-edge + coordinate audit.
  void run_gate6_high_conflict(const fs::path &fixture_compact, const fs::path &work_root,
                               const Matrix<float> &init_x, const Matrix<float> &init_y, const Matrix<float> &ins_x,
                               const Matrix<float> &ins_y, const Matrix<float> &qx, const Matrix<float> &qy,
                               bool dram, unsigned acar_angle, LockWaitStats &telemetry) {
    const fs::path dir = work_root / (std::string("gate6-") + (dram ? "dram-" : "pmem-") +
                                      (acar_angle ? "g3" : "g1"));
    copy_fixture(fixture_compact, dir);
    auto opt = base_options(dram, true, acar_angle);
    opt.update_threads = 8;
    if (acar_angle)
      opt.deferred_backlinks = 1;
    DualUpdate index(dir.string(), opt);

    std::atomic<bool> stop_queries{false};
    std::atomic<uint64_t> total_queries{0};
    std::mutex err_mutex;
    std::exception_ptr first_err;
    std::vector<LockWaitStats> q_locks(4);
    const std::array<float, 5> alphas = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};

    FixedThreadPool query_pool(4);
    std::vector<std::future<void>> q_futures;
    for (unsigned q = 0; q < 4; ++q) {
      q_futures.push_back(query_pool.submit([&, q](unsigned) {
        try {
          size_t iter = 0;
          while (!stop_queries.load(std::memory_order_acquire)) {
            const size_t qi = (q * 29 + iter) % std::min<size_t>(qx.n, 200);
            const float alpha = alphas[(q + iter) % alphas.size()];
            QueryWork w;
            const auto res = index.search(qx.row(qi), qy.row(qi), alpha, 10, 80, 80, w);
            q_locks[q].add(w.locks);
            for (const auto &r : res) {
              check(r.id < index.allocated() && index.committed(r.id), "Gate 6: uncommitted/OOB ID");
              const float *px = r.tag < 5000 ? init_x.row(r.tag) : ins_x.row(r.tag - 5000);
              const float *py = r.tag < 5000 ? init_y.row(r.tag) : ins_y.row(r.tag - 5000);
              const float expected = dual_exact_distance(qx.row(qi), qy.row(qi), px, py, init_x.d, init_y.d, alpha);
              check(std::abs(r.distance - expected) < 1e-3f,
                    "Gate 6: distance mismatch id=" + std::to_string(r.id) + " tag=" + std::to_string(r.tag) +
                        " got=" + std::to_string(r.distance) + " exp=" + std::to_string(expected));
            }
            ++total_queries;
            ++iter;
          }
        } catch (...) {
          std::lock_guard<std::mutex> lock(err_mutex);
          if (!first_err)
            first_err = std::current_exception();
          stop_queries.store(true, std::memory_order_release);
        }
      }));
    }

    // 8 concurrent threads inserting 500 points (20 shared topology pages, 16 shared PQ pages,
    // 250 shared coordinate pages, plus heavy backlink page contention).
    {
      AioContextGuard aio;
      LockWaitStats upd_locks;
      LockStatsScope scope(&upd_locks);
      IOStats io;
      index.insert_batch(ins_x.data.data(), ins_y.data.data(), 500, 5000, io, 8);
      if (acar_angle)
        index.refresh_intervals(io, 8, 3);
      telemetry.add(upd_locks);
    }

    stop_queries.store(true, std::memory_order_release);
    for (auto &f : q_futures)
      f.get();
    query_pool.shutdown();
    if (first_err)
      std::rethrow_exception(first_err);
    for (const auto &ql : q_locks)
      telemetry.add(ql);

    const auto summary = full_audit(index, acar_angle != 0, true, &init_x, &init_y, &ins_x, &ins_y);
    check(index.allocated() == 5500, "Gate 6: expected 5500 allocated points");
    std::cout << "[PASS] Gate 6 (" << (dram ? "DRAM" : "PMEM") << ", " << (acar_angle ? "G3" : "G1")
              << "): 8-thread high-conflict insert + concurrent queries (" << total_queries.load()
              << " queries, edges=" << summary.edges << ", new_zero=0, full edge+coord+incoming audit PASS)\n";
  }

  // Gate 7: Slot reclamation under slow query + rapid delete/insert + multi-epoch FIFO + PQ compaction.
  void run_gate7_reclaim_slow_query(const fs::path &fixture_compact, const fs::path &work_root,
                                    const Matrix<float> &init_x, const Matrix<float> &init_y,
                                    const Matrix<float> &ins_x, const Matrix<float> &ins_y, const Matrix<float> &qx,
                                    const Matrix<float> &qy, bool dram, LockWaitStats &telemetry) {
    const fs::path dir = work_root / (dram ? "gate7-reclaim-dram" : "gate7-reclaim-disk");
    copy_fixture(fixture_compact, dir);
    auto opt = base_options(dram, true, 10);
    opt.deferred_backlinks = 1;
    opt.reclaim_slots = true;
    opt.max_points = 6000;
    DualUpdate index(dir.string(), opt);

    std::atomic<bool> query_paused{false};
    std::atomic<bool> release_query{false};
    ConcurrentHooks hooks;
    hooks.on_query_after_topo_page = [&](uint64_t gen, uint64_t) {
      if (gen == 0 && !query_paused.exchange(true, std::memory_order_acq_rel)) {
        while (!release_query.load(std::memory_order_acquire))
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    };
    index.set_concurrent_hooks(&hooks);

    std::vector<QueryResult> slow_res;
    QueryWork slow_work;
    std::thread slow_query([&] {
      AioContextGuard aio;
      slow_res = index.search(qx.row(0), qy.row(0), 0.5f, 10, 80, 80, slow_work);
    });

    while (!query_paused.load(std::memory_order_acquire))
      std::this_thread::sleep_for(std::chrono::milliseconds(1));

    {
      AioContextGuard aio;
      IOStats io;
      // Delete batch 1 (80 points) -> gen 1. Slow query in gen 0 MUST block reclamation.
      for (uint32_t id = 100; id < 180; ++id)
        check(index.erase(id), "Gate 7: erase batch 1 failed");
      index.consolidate(io, 4);
      check(index.current_generation() == 1, "Gate 7: expected gen 1");
      check(index.reclaimed_free_count() == 0, "Gate 7: slots entered free list before slow query finished!");
      check(index.reclaimed_pending_count() == 80,
            "Gate 7: expected 80 pending slots, got " + std::to_string(index.reclaimed_pending_count()));

      // Delete batch 2 (40 points) -> gen 2. Even though gen 1 has 0 queries, gen 0 slow query MUST block BOTH!
      for (uint32_t id = 200; id < 240; ++id)
        check(index.erase(id), "Gate 7: erase batch 2 failed");
      index.consolidate(io, 4);
      check(index.current_generation() == 2, "Gate 7: expected gen 2");
      check(index.reclaimed_free_count() == 0, "Gate 7: multi-epoch FIFO failed — gen 1 slots leaked before gen 0 exited!");
      check(index.reclaimed_pending_count() == 120,
            "Gate 7: expected 120 pending slots, got " + std::to_string(index.reclaimed_pending_count()));

      // Rapid insert 30 points while slow query is still alive: MUST append (0 reused), NEVER overwrite pending slots.
      index.insert_batch(ins_x.data.data(), ins_y.data.data(), 30, 5000, io, 4);
      check(index.reclaimed_reused_total() == 0, "Gate 7: pending slot overwritten while slow query was alive!");
      check(index.allocated() == 5030, "Gate 7: expected append to 5030 while slow query alive");

      // Online PQ repack while slow query is alive: skips all 120 deleted points (live = 4910).
      index.repack_pq(io, 0);
      const size_t expected_pq_pages = (4910 + 31) / 32;
      check(index.published_page_count(File::pq) == expected_pq_pages,
            "Gate 7: repack_pq did not skip deleted points (got " +
                std::to_string(index.published_page_count(File::pq)) + " vs " + std::to_string(expected_pq_pages) + ")");
    }

    // Release slow query and verify its results are completely intact.
    release_query.store(true, std::memory_order_release);
    slow_query.join();
    index.set_concurrent_hooks(nullptr);
    telemetry.add(slow_work.locks);
    check(slow_res.size() == 10, "Gate 7: slow query returned fewer than 10 results");
    for (const auto &r : slow_res) {
      check(!index.deleted(r.id), "Gate 7: slow query returned deleted ID");
      const float *px = r.tag < 5000 ? init_x.row(r.tag) : ins_x.row(r.tag - 5000);
      const float *py = r.tag < 5000 ? init_y.row(r.tag) : ins_y.row(r.tag - 5000);
      const float expected = dual_exact_distance(qx.row(0), qy.row(0), px, py, init_x.d, init_y.d, 0.5f);
      check(std::abs(r.distance - expected) < 1e-3f, "Gate 7: slow query read corrupted coordinates");
    }

    // Immediately after slow query exits, all 120 pending slots must enter the free list.
    check(index.reclaimed_pending_count() == 0,
          "Gate 7: pending slots did not drain after slow query exited: " +
              std::to_string(index.reclaimed_pending_count()));
    check(index.reclaimed_free_count() == 120,
          "Gate 7: expected 120 free slots after slow query exited, got " +
              std::to_string(index.reclaimed_free_count()));

    // Insert 150 points: 120 must reuse reclaimed slots, only 30 append -> allocated == 5060.
    {
      AioContextGuard aio;
      IOStats io;
      index.insert_batch(ins_x.row(30), ins_y.row(30), 150, 5030, io, 4);
      check(index.reclaimed_reused_total() == 120,
            "Gate 7: expected 120 reused slots, got " + std::to_string(index.reclaimed_reused_total()));
      check(index.reclaimed_free_count() == 0, "Gate 7: expected 0 free slots remaining");
      check(index.allocated() == 5060, "Gate 7: expected allocated == 5060 after reusing 120 slots");

      // Verify newly inserted points on recycled slots are searchable by their NEW external tag.
      for (uint64_t new_tag : {5030ULL, 5075ULL, 5149ULL}) {
        QueryWork w;
        const auto res = index.search(ins_x.row(new_tag - 5000), ins_y.row(new_tag - 5000), 0.5f, 10, 80, 80, w);
        check(!res.empty() && res[0].tag == new_tag && res[0].distance < 1e-3f,
              "Gate 7: recycled point tag=" + std::to_string(new_tag) + " not found cleanly");
      }

      // Erase 10 reused points by their NEW external tag (and verify old dead tags return false).
      check(!index.erase(100), "Gate 7: erasing already-reclaimed old tag 100 should return false");
      for (uint64_t t = 5030; t < 5040; ++t)
        check(index.erase(t), "Gate 7: erase newly reused tag failed: " + std::to_string(t));
      index.consolidate(io, 4);
      check(index.reclaimed_free_count() == 10 && index.reclaimed_pending_count() == 0,
            "Gate 7: expected 10 immediately reclaimed slots after second delete cycle");
      index.repack_pq(io, 0);
      const size_t pq_after = (index.live_points() + 31) / 32;
      check(index.published_page_count(File::pq) == pq_after, "Gate 7: final repack_pq size mismatch");
    }

    const auto summary = full_audit(index, true, false, &init_x, &init_y, &ins_x, &ins_y);
    std::cout << "[PASS] Gate 7 (" << (dram ? "DRAM" : "DISK")
              << "): slow-query + multi-epoch FIFO reclamation + PQ compaction (reused="
              << index.reclaimed_reused_total() << ", alloc=" << index.allocated() << ", live=" << index.live_points()
              << ", edges=" << summary.edges << ", new_zero=" << summary.new_zero_indegree << ")\n";
  }

  // Gate 8: Multi-round high-concurrency stress with reclaim_slots=true + refresh + repack_pq.
  void run_gate8_reclaim_stress(const fs::path &fixture_compact, const fs::path &work_root,
                                const Matrix<float> &init_x, const Matrix<float> &init_y,
                                const Matrix<float> &ins_x, const Matrix<float> &ins_y, const Matrix<float> &qx,
                                const Matrix<float> &qy, bool dram, LockWaitStats &telemetry) {
    const fs::path dir = work_root / (dram ? "gate8-reclaim-stress-dram" : "gate8-reclaim-stress-disk");
    copy_fixture(fixture_compact, dir);
    auto opt = base_options(dram, true, 10);
    opt.deferred_backlinks = 1;
    opt.reclaim_slots = true;
    opt.update_threads = 8;
    // Strictly less than 5000 + 4 * 150 = 5600 so test FAILS unless slot reclamation truly works!
    opt.max_points = 5400;
    DualUpdate index(dir.string(), opt);

    FixedThreadPool query_pool(4);
    std::atomic<bool> stop_queries{false};
    std::atomic<uint64_t> total_queries{0};
    std::mutex err_mutex;
    std::exception_ptr first_err;
    std::vector<LockWaitStats> q_locks(4);
    std::vector<std::future<void>> q_futures;
    const std::array<float, 5> alphas = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};

    for (unsigned q = 0; q < 4; ++q) {
      q_futures.push_back(query_pool.submit([&, q](unsigned) {
        try {
          uint64_t iter = 0;
          while (!stop_queries.load(std::memory_order_acquire)) {
            const size_t qi = (iter * 7 + q * 13) % qx.n;
            const float alpha = alphas[(iter + q) % alphas.size()];
            QueryWork w;
            const auto res = index.search(qx.row(qi), qy.row(qi), alpha, 10, 80, 80, w);
            q_locks[q].add(w.locks);
            for (const auto &r : res) {
              check(r.id < index.allocated() && index.committed(r.id), "Gate 8: uncommitted/OOB ID");
              const float *px = r.tag < 5000 ? init_x.row(r.tag) : ins_x.row(r.tag - 5000);
              const float *py = r.tag < 5000 ? init_y.row(r.tag) : ins_y.row(r.tag - 5000);
              const float expected = dual_exact_distance(qx.row(qi), qy.row(qi), px, py, init_x.d, init_y.d, alpha);
              check(std::abs(r.distance - expected) < 1e-3f,
                    "Gate 8: distance mismatch id=" + std::to_string(r.id) + " tag=" + std::to_string(r.tag));
            }
            ++total_queries;
            ++iter;
          }
        } catch (...) {
          std::lock_guard<std::mutex> lock(err_mutex);
          if (!first_err)
            first_err = std::current_exception();
          stop_queries.store(true, std::memory_order_release);
        }
      }));
    }

    {
      AioContextGuard aio;
      LockWaitStats upd_locks;
      LockStatsScope scope(&upd_locks);
      IOStats io;
      for (unsigned r = 0; r < 4; ++r) {
        index.insert_batch(ins_x.row(r * 150), ins_y.row(r * 150), 150, 5000 + r * 150, io, 8);
        for (uint32_t d = 0; d < 150; ++d)
          check(index.erase(300 + r * 150 + d), "Gate 8: erase failed");
        index.consolidate(io, 8);
        if ((r + 1) % 2 == 0) {
          index.refresh_intervals(io, 8, 3);
          index.repack_pq(io, 0);
        }
      }
      telemetry.add(upd_locks);
    }

    stop_queries.store(true, std::memory_order_release);
    for (auto &f : q_futures)
      f.get();
    query_pool.shutdown();
    if (first_err)
      std::rethrow_exception(first_err);
    for (const auto &ql : q_locks)
      telemetry.add(ql);

    check(index.allocated() <= 5400, "Gate 8: allocated exceeded max_points bound");
    check(index.reclaimed_reused_total() >= 300,
          "Gate 8: expected >= 300 reused slots, got " + std::to_string(index.reclaimed_reused_total()));
    const size_t pq_pages = index.published_page_count(File::pq);
    const size_t expected_pq = (index.live_points() + 31) / 32;
    check(pq_pages == expected_pq,
          "Gate 8: PQ pages after repack mismatch (" + std::to_string(pq_pages) + " vs " + std::to_string(expected_pq) +
              ")");
    const auto summary = full_audit(index, true, false, &init_x, &init_y, &ins_x, &ins_y);
    std::cout << "[PASS] Gate 8 (" << (dram ? "DRAM" : "DISK")
              << "): 4-round 8-thread reclaim+refresh+repack stress (" << total_queries.load()
              << " queries, alloc=" << index.allocated() << ", reused=" << index.reclaimed_reused_total()
              << ", pq_pages=" << pq_pages << ", edges=" << summary.edges << ", new_zero=" << summary.new_zero_indegree
              << ")\n";
  }

  void print_telemetry(const LockWaitStats &s) {
    auto pct = [&](uint64_t ns) {
      return s.query_total_ns ? (100.0 * double(ns) / double(s.query_total_ns)) : 0.0;
    };
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n=== Lock Wait Telemetry Summary (Requirement 4) ===\n"
              << "queries=" << s.query_count << " query_total_ms=" << (double(s.query_total_ns) / 1e6) << "\n"
              << "epoch_read_wait_ms=" << (double(s.epoch_read_wait_ns) / 1e6) << " (" << pct(s.epoch_read_wait_ns)
              << "% of query time, calls=" << s.epoch_read_calls << ")\n"
              << "epoch_write_wait_ms=" << (double(s.epoch_write_wait_ns) / 1e6) << " (" << pct(s.epoch_write_wait_ns)
              << "% of query time, calls=" << s.epoch_write_calls << ")\n"
              << "slot_publish_wait_ms=" << (double(s.slot_publish_wait_ns) / 1e6) << " ("
              << pct(s.slot_publish_wait_ns) << "% of query time, calls=" << s.slot_publish_calls << ")\n"
              << "deletion_wait_ms=" << (double(s.deletion_wait_ns) / 1e6) << " (" << pct(s.deletion_wait_ns)
              << "% of query time, calls=" << s.deletion_calls << ")\n"
              << "incoming_wait_ms=" << (double(s.incoming_wait_ns) / 1e6) << " (" << pct(s.incoming_wait_ns)
              << "% of query time, calls=" << s.incoming_calls << ")\n";
  }

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: check_concurrent_gates SMALL_FIXTURE_ROOT WORK_DIR MODE [PARITY_OUT]\n"
              << "  MODE: dram | pmem | parity-only | all\n";
    return 2;
  }
  try {
    const fs::path small_root = argv[1];
    const fs::path work_root = argv[2];
    const std::string mode = argv[3];
    const std::string parity_out = argc >= 5 ? argv[4] : (work_root / "gate4-parity.txt").string();
    fs::create_directories(work_root);

    const fs::path compact = small_root / "compact";
    const Matrix<float> init_x((small_root / "initial-x.bin").string());
    const Matrix<float> init_y((small_root / "initial-y.bin").string());
    const Matrix<float> ins_x((small_root / "insert-x.bin").string());
    const Matrix<float> ins_y((small_root / "insert-y.bin").string());
    const Matrix<float> qx((small_root / "report/x.bin").string());
    const Matrix<float> qy((small_root / "report/y.bin").string());

    LockWaitStats telemetry;

    if (mode == "parity-only") {
      run_gate4_parity(compact, work_root, ins_x, ins_y, qx, qy, parity_out);
      return 0;
    }

    if (mode == "dram" || mode == "all") {
      run_gate1(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, telemetry);
      run_gate2(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, 0, telemetry);
      run_gate2(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, 10, telemetry);
      run_gate4_parity(compact, work_root, ins_x, ins_y, qx, qy, parity_out);
      run_gate5(compact, work_root, qx, qy, true, telemetry);
      run_gate6_high_conflict(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, 0, telemetry);
      run_gate6_high_conflict(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, 10, telemetry);
      run_gate7_reclaim_slow_query(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, telemetry);
      run_gate8_reclaim_stress(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, true, telemetry);
    }
    if (mode == "pmem" || mode == "disk" || mode == "all") {
      run_gate1(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, false, telemetry);
      run_gate2(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, false, 10, telemetry);
      run_gate5(compact, work_root, qx, qy, false, telemetry);
      run_gate6_high_conflict(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, false, 10, telemetry);
      run_gate7_reclaim_slow_query(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, false, telemetry);
      run_gate8_reclaim_stress(compact, work_root, init_x, init_y, ins_x, ins_y, qx, qy, false, telemetry);
    }

    print_telemetry(telemetry);
    std::cout << "\nALL REQUESTED CONCURRENT GATES PASSED.\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << err.what() << "\n";
    return 1;
  }
}
