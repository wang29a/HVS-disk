#include "../implementation/dual_update.h"
#include "thread_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

using namespace hvs_update;
using namespace hvs_update::concurrent;
namespace fs = std::filesystem;

namespace {

  constexpr std::array<float, 5> kAlphas = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
  constexpr std::array<const char *, 5> kAlphaNames = {"0.1", "0.3", "0.5", "0.7", "0.9"};

  void require(bool ok, const std::string &msg) {
    if (!ok)
      throw std::runtime_error(msg);
  }

  void pin_current_thread(const std::vector<int> &cpus) {
#ifdef __linux__
    if (cpus.empty())
      return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : cpus)
      CPU_SET(cpu, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) cpus;
#endif
  }

  double peak_rss_mib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0)
      return 0.0;
#ifdef __APPLE__
    return double(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return double(ru.ru_maxrss) / 1024.0;
#endif
  }

  double current_rss_mib() {
#ifdef __linux__
    std::ifstream in("/proc/self/statm");
    uint64_t size_pages = 0, rss_pages = 0;
    if (in >> size_pages >> rss_pages)
      return double(rss_pages * 4096ULL) / (1024.0 * 1024.0);
#endif
    return peak_rss_mib();
  }

  std::vector<int> parse_cpu_list(const std::string &spec) {
    std::vector<int> out;
    if (spec.empty() || spec == "-")
      return out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty())
        continue;
      const auto dash = item.find('-');
      if (dash == std::string::npos) {
        out.push_back(std::stoi(item));
      } else {
        const int lo = std::stoi(item.substr(0, dash));
        const int hi = std::stoi(item.substr(dash + 1));
        for (int c = lo; c <= hi; ++c)
          out.push_back(c);
      }
    }
    return out;
  }

  std::vector<unsigned> parse_uint_list(const std::string &spec) {
    std::vector<unsigned> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ','))
      if (!item.empty())
        out.push_back(static_cast<unsigned>(std::stoul(item)));
    return out;
  }

  template<typename T>
  struct Matrix {
    uint32_t n = 0, d = 0;
    std::vector<T> data;
    Matrix() = default;
    explicit Matrix(const std::string &path) {
      std::ifstream in(path, std::ios::binary);
      require(bool(in), "open matrix: " + path);
      in.read(reinterpret_cast<char *>(&n), sizeof(n));
      in.read(reinterpret_cast<char *>(&d), sizeof(d));
      require(n && d && bool(in), "read matrix header: " + path);
      data.resize(size_t(n) * d);
      in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
      require(bool(in) && in.peek() == EOF, "read matrix body: " + path);
    }
    const T *row(size_t i) const {
      return data.data() + i * d;
    }
  };

  double percentile(std::vector<double> values, double p) {
    if (values.empty())
      return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = p * double(values.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(values.size() - 1, lo + 1);
    const double frac = idx - double(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
  }

  double recall_at_k(const std::vector<QueryResult> &res, const uint32_t *gt_row, unsigned k) {
    unsigned hits = 0;
    const size_t lim = std::min<size_t>(k, res.size());
    for (size_t i = 0; i < lim; ++i) {
      for (unsigned j = 0; j < k; ++j) {
        if (res[i].tag == gt_row[j]) {
          ++hits;
          break;
        }
      }
    }
    return double(hits) / double(k);
  }

  double recall_at_k_tags(const std::array<uint64_t, 10> &tags, uint8_t count, const uint32_t *gt_row) {
    unsigned hits = 0;
    const size_t lim = std::min<size_t>(10, count);
    for (size_t i = 0; i < lim; ++i) {
      for (unsigned j = 0; j < 10; ++j) {
        if (tags[i] == gt_row[j]) {
          ++hits;
          break;
        }
      }
    }
    return double(hits) / 10.0;
  }

  double wall_now_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
  }

  // Smooth per-point token bucket (Guava SmoothBursty reservation semantics).
  // Thread-safe across 8 update workers without thundering-herd wakeups; never slows down
  // a worker when the backend falls behind target rate (tokens refill to burst while busy).
  class TokenBucket {
   public:
    explicit TokenBucket(double rate_per_sec, double burst_tokens = 1.0)
        : rate_(rate_per_sec),
          burst_(std::max(1.0, burst_tokens)),
          tokens_(std::min(1.0, std::max(1.0, burst_tokens))),
          last_ns_(steady_now_ns()) {}

    void reset() {
      std::lock_guard<std::mutex> lock(mu_);
      tokens_ = std::min(1.0, burst_);
      last_ns_ = steady_now_ns();
    }

    bool acquire(double cost, const std::atomic<bool> *stop = nullptr) {
      if (rate_ <= 0.0 || cost <= 0.0)
        return !(stop && stop->load(std::memory_order_acquire));
      uint64_t wait_ns = 0;
      {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t now = steady_now_ns();
        const double elapsed_s = double(now - last_ns_) / 1e9;
        tokens_ = std::min(burst_, tokens_ + elapsed_s * rate_);
        last_ns_ = now;
        tokens_ -= cost;
        if (tokens_ < 0.0)
          wait_ns = static_cast<uint64_t>((-tokens_ / rate_) * 1e9);
      }
      if (wait_ns > 0) {
        const uint64_t deadline = steady_now_ns() + wait_ns;
        while (steady_now_ns() < deadline) {
          if (stop && stop->load(std::memory_order_acquire))
            return false;
          const uint64_t rem = deadline - steady_now_ns();
          if (rem > 500000ULL)
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(std::min<uint64_t>(rem - 200000ULL, 5000000ULL)));
          else
            std::this_thread::yield();
        }
      }
      return !(stop && stop->load(std::memory_order_acquire));
    }

   private:
    double rate_;
    double burst_;
    std::mutex mu_;
    double tokens_;
    uint64_t last_ns_;
  };

  struct Config {
    std::string mode = "mixed";  // tune-l | query-only | open-query-only | saturate | update-only | mixed | delete-probe
    std::string index_dir;
    std::string trace_dir;
    std::string query_dir;
    std::string gt_dir;
    std::string out_dir;
    std::string method = "G3-final";  // G1 | G3-final | G3-lite
    std::string pq_order;
    std::string center_state;
    std::string update_cpus_spec;
    std::string query_cpus_spec;
    std::string pacer_cpus_spec;
    std::string l_list_spec = "30,40,50,60,70,80,90,100,120,140,160,180,200";
    bool dram = false;
    bool concurrent_query = true;
    bool reclaim_slots = false;
    bool only_insert = false;
    bool only_delete = false;
    bool r5_trace = false;
    bool run_audit = false;
    uint32_t max_points = 0;
    unsigned rounds = 10;
    unsigned update_threads = 8;
    unsigned query_threads = 8;
    unsigned L = 100;
    unsigned eval_L = 0;
    unsigned k = 10;
    unsigned query_rounds = 3;
    unsigned warmup_sec = 10;
    unsigned duration_sec = 30;
    unsigned window_sec = 10;
    unsigned refresh_every = 5;
    unsigned refresh_min_stale = 3;
    unsigned refresh_max_threads = 0;
    unsigned refresh_chunk_groups = 0;
    double refresh_rate = 0.0;
    bool repack_prealloc = false;
    double repack_write_mib_s = 0.0;
    unsigned pq_page_kib = 4;
    unsigned coord_page_kib = 8;
    double target_qps = 100.0;
    double update_rate = 0.0;  // <= 0 means unlimited (Step C); > 0 enables token-bucket pacing (pts/s)
    double probe_qps = 20.0;
    float tune_alpha = 0.5f;
    uint64_t seed = 20261201;
  };

  Config parse_args(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto next = [&]() -> std::string {
        require(i + 1 < argc, "missing value for " + arg);
        return argv[++i];
      };
      if (arg == "--mode")
        cfg.mode = next();
      else if (arg == "--index")
        cfg.index_dir = next();
      else if (arg == "--trace")
        cfg.trace_dir = next();
      else if (arg == "--queries")
        cfg.query_dir = next();
      else if (arg == "--gt")
        cfg.gt_dir = next();
      else if (arg == "--out")
        cfg.out_dir = next();
      else if (arg == "--method")
        cfg.method = next();
      else if (arg == "--pq-order")
        cfg.pq_order = next();
      else if (arg == "--center-state")
        cfg.center_state = next();
      else if (arg == "--update-cpus")
        cfg.update_cpus_spec = next();
      else if (arg == "--query-cpus")
        cfg.query_cpus_spec = next();
      else if (arg == "--pacer-cpus")
        cfg.pacer_cpus_spec = next();
      else if (arg == "--l-list")
        cfg.l_list_spec = next();
      else if (arg == "--dram")
        cfg.dram = std::stoi(next()) != 0;
      else if (arg == "--concurrent-query")
        cfg.concurrent_query = std::stoi(next()) != 0;
      else if (arg == "--reclaim-slots")
        cfg.reclaim_slots = std::stoi(next()) != 0;
      else if (arg == "--only-insert")
        cfg.only_insert = true;
      else if (arg == "--only-delete")
        cfg.only_delete = true;
      else if (arg == "--r5-trace")
        cfg.r5_trace = true;
      else if (arg == "--audit")
        cfg.run_audit = true;
      else if (arg == "--max-points")
        cfg.max_points = static_cast<uint32_t>(std::stoul(next()));
      else if (arg == "--rounds")
        cfg.rounds = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--update-threads")
        cfg.update_threads = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--query-threads")
        cfg.query_threads = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--L")
        cfg.L = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--eval-L")
        cfg.eval_L = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--query-rounds")
        cfg.query_rounds = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--warmup-sec")
        cfg.warmup_sec = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--duration-sec")
        cfg.duration_sec = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--window-sec")
        cfg.window_sec = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--refresh-every")
        cfg.refresh_every = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--refresh-min-stale")
        cfg.refresh_min_stale = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--refresh-max-threads")
        cfg.refresh_max_threads = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--refresh-chunk-groups")
        cfg.refresh_chunk_groups = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--refresh-rate")
        cfg.refresh_rate = std::stod(next());
      else if (arg == "--repack-prealloc")
        cfg.repack_prealloc = std::stoi(next()) != 0;
      else if (arg == "--repack-write-mib-s")
        cfg.repack_write_mib_s = std::stod(next());
      else if (arg == "--pq-page-kib")
        cfg.pq_page_kib = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--coord-page-kib")
        cfg.coord_page_kib = static_cast<unsigned>(std::stoul(next()));
      else if (arg == "--target-qps")
        cfg.target_qps = std::stod(next());
      else if (arg == "--update-rate")
        cfg.update_rate = std::stod(next());
      else if (arg == "--probe-qps")
        cfg.probe_qps = std::stod(next());
      else if (arg == "--tune-alpha")
        cfg.tune_alpha = std::stof(next());
      else if (arg == "--seed")
        cfg.seed = std::stoull(next());
      else
        throw std::runtime_error("unknown option: " + arg);
    }
    require(!cfg.index_dir.empty() && !cfg.out_dir.empty(), "--index and --out are required");
    return cfg;
  }

  Options build_options(const Config &cfg) {
    Options opt;
    opt.max_points = cfg.max_points;
    opt.L_ins = 100;
    opt.C_ins = 100;
    opt.degree = 40;
    opt.update_threads = cfg.update_threads;
    opt.exact_reprune = true;
    opt.dram = cfg.dram;
    opt.concurrent_query = cfg.concurrent_query;
    opt.reclaim_slots = cfg.reclaim_slots;
    opt.refresh_max_threads = cfg.refresh_max_threads;
    opt.refresh_chunk_groups = cfg.refresh_chunk_groups;
    opt.refresh_rate_rows_per_s = cfg.refresh_rate;
    opt.repack_prealloc_pq = cfg.repack_prealloc;
    opt.repack_write_mib_per_s = cfg.repack_write_mib_s;
    opt.update_cpus = parse_cpu_list(cfg.update_cpus_spec);
    opt.report_delete_indegree = true;
    opt.uniform_update_simd = true;
    opt.insert_simd_exact = true;
    opt.repair_simd_exact = true;
    opt.insert_batch_writes = true;
    opt.repair_parallel_plan = true;
    opt.repair_batch_writes = true;
    opt.pq_page_bytes = cfg.pq_page_kib * 1024;
    opt.coord_page_bytes = cfg.coord_page_kib * 1024;
    opt.pq_order = cfg.pq_order;
    opt.center_state = cfg.center_state;
    const bool is_g3 = cfg.method == "G3-final" || cfg.method == "G3-lite";
    require(cfg.method == "G1" || is_g3, "unsupported --method: " + cfg.method);
    if (is_g3) {
      opt.acar_angle = 10;
      opt.deferred_backlinks = 1;
      opt.repair_expand_deleted_only = true;
      opt.repair_batch_reads = true;
      opt.repair_entry_reuse = true;
    }
    if (cfg.method == "G3-lite")
      opt.repair_skip_incoming = true;
    return opt;
  }

  std::string format_locks_json(const LockWaitStats &s) {
    auto pct = [&](uint64_t ns) {
      return s.query_total_ns ? (100.0 * double(ns) / double(s.query_total_ns)) : 0.0;
    };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"queries\":" << s.query_count << ",\"query_total_ms\":" << (double(s.query_total_ns) / 1e6)
        << ",\"epoch_read_ms\":" << (double(s.epoch_read_wait_ns) / 1e6)
        << ",\"epoch_read_pct\":" << pct(s.epoch_read_wait_ns)
        << ",\"epoch_write_ms\":" << (double(s.epoch_write_wait_ns) / 1e6)
        << ",\"epoch_write_pct\":" << pct(s.epoch_write_wait_ns)
        << ",\"slot_publish_ms\":" << (double(s.slot_publish_wait_ns) / 1e6)
        << ",\"slot_publish_pct\":" << pct(s.slot_publish_wait_ns)
        << ",\"deletion_ms\":" << (double(s.deletion_wait_ns) / 1e6)
        << ",\"deletion_pct\":" << pct(s.deletion_wait_ns)
        << ",\"incoming_ms\":" << (double(s.incoming_wait_ns) / 1e6)
        << ",\"incoming_pct\":" << pct(s.incoming_wait_ns)
        << ",\"page_version_rejects\":" << s.page_version_rejects << "}";
    return oss.str();
  }

  // Samples /proc/self/statm every 50 ms during a switch/refresh/repack window to record peak RSS.
  struct RssWindowResult {
    double before_mib = 0.0;
    double peak_mib = 0.0;
    double after_mib = 0.0;
  };

  class RssPeakTracker {
   public:
    RssPeakTracker() : before_(current_rss_mib()), peak_(before_) {
      sampler_ = std::thread([this]() {
        while (!stop_.load(std::memory_order_acquire)) {
          const double cur = current_rss_mib();
          double prev = peak_.load(std::memory_order_relaxed);
          while (cur > prev && !peak_.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
      });
    }
    ~RssPeakTracker() {
      stop();
    }
    RssWindowResult stop() {
      if (!stopped_) {
        stopped_ = true;
        stop_.store(true, std::memory_order_release);
        if (sampler_.joinable())
          sampler_.join();
        after_ = current_rss_mib();
        double prev = peak_.load(std::memory_order_relaxed);
        if (after_ > prev)
          peak_.store(after_, std::memory_order_relaxed);
      }
      return {before_, peak_.load(std::memory_order_relaxed), after_};
    }

   private:
    double before_ = 0.0;
    double after_ = 0.0;
    std::atomic<double> peak_{0.0};
    std::atomic<bool> stop_{false};
    bool stopped_ = false;
    std::thread sampler_;
  };

  void run_tune_l(const Config &cfg) {
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    std::ostringstream aname;
    aname << std::fixed << std::setprecision(1) << cfg.tune_alpha;
    const Matrix<uint32_t> gt(cfg.gt_dir + "/gt-" + aname.str() + ".bin");
    require(qx.n == qy.n && qx.n == gt.n, "tune query/gt count mismatch");

    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    FixedThreadPool pool(cfg.query_threads, query_cpus);
    const auto ls = parse_uint_list(cfg.l_list_spec);

    fs::create_directories(cfg.out_dir);
    std::ofstream out(cfg.out_dir + "/tune-l.jsonl");
    unsigned chosen_l = 0;

    for (unsigned L : ls) {
      std::atomic<size_t> next_q{0};
      std::vector<double> recalls(qx.n, 0.0);
      std::vector<uint64_t> pq_pages(cfg.query_threads, 0);
      const uint64_t t0 = steady_now_ns();
      std::vector<std::future<void>> futs;
      for (unsigned w = 0; w < cfg.query_threads; ++w) {
        futs.push_back(pool.submit([&, w](unsigned) {
          for (;;) {
            const size_t qi = next_q.fetch_add(1, std::memory_order_relaxed);
            if (qi >= qx.n)
              break;
            QueryWork work;
            const auto res = index.search(qx.row(qi), qy.row(qi), cfg.tune_alpha, cfg.k, L, L, work);
            recalls[qi] = recall_at_k(res, gt.row(qi), cfg.k);
            pq_pages[w] += work.io.read_pages[static_cast<unsigned>(File::pq)];
          }
        }));
      }
      for (auto &f : futs)
        f.get();
      const double elapsed_s = double(steady_now_ns() - t0) / 1e9;
      const double mean_recall = std::accumulate(recalls.begin(), recalls.end(), 0.0) / double(qx.n);
      const uint64_t total_pq = std::accumulate(pq_pages.begin(), pq_pages.end(), uint64_t(0));
      if (!chosen_l && mean_recall >= 0.95)
        chosen_l = L;
      std::ostringstream line;
      line << std::fixed << std::setprecision(6)
           << "{\"L\":" << L << ",\"alpha\":" << cfg.tune_alpha << ",\"recall10\":" << mean_recall
           << ",\"qps\":" << (double(qx.n) / elapsed_s)
           << ",\"mean_pq_pages\":" << (double(total_pq) / double(qx.n)) << "}";
      out << line.str() << "\n";
      std::cout << line.str() << "\n" << std::flush;
    }
    std::ofstream summary(cfg.out_dir + "/tune-l-summary.json");
    summary << "{\"chosen_L\":" << chosen_l << ",\"alpha\":" << cfg.tune_alpha
            << ",\"concurrent_query\":" << (cfg.concurrent_query ? "true" : "false") << "}\n";
    std::cout << "chosen_L=" << chosen_l << "\n";
  }

  // Calibrate L so 5-alpha mean Recall@10 on the initial graph is ~95% (smallest L >= 0.95).
  void run_tune_l_5alpha(const Config &cfg) {
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    std::array<Matrix<uint32_t>, 5> gts;
    for (size_t a = 0; a < 5; ++a) {
      gts[a] = Matrix<uint32_t>(cfg.gt_dir + "/gt-" + kAlphaNames[a] + ".bin");
      require(qx.n == qy.n && qx.n == gts[a].n, "tune-5alpha query/gt count mismatch");
    }

    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    FixedThreadPool pool(cfg.query_threads, query_cpus);
    const auto ls = parse_uint_list(cfg.l_list_spec);

    fs::create_directories(cfg.out_dir);
    std::ofstream out(cfg.out_dir + "/tune-l-5alpha.jsonl");
    unsigned chosen_l = 0;
    unsigned closest_l = 0;
    double best_diff = 1e9;
    double chosen_mean = 0.0;
    double closest_mean = 0.0;

    for (unsigned L : ls) {
      std::array<double, 5> alpha_recalls{};
      std::array<double, 5> alpha_qps{};
      for (size_t a = 0; a < 5; ++a) {
        std::atomic<size_t> next_q{0};
        std::vector<double> recalls(qx.n, 0.0);
        const uint64_t t0 = steady_now_ns();
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < cfg.query_threads; ++w) {
          futs.push_back(pool.submit([&, a](unsigned) {
            for (;;) {
              const size_t qi = next_q.fetch_add(1, std::memory_order_relaxed);
              if (qi >= qx.n)
                break;
              QueryWork work;
              const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[a], cfg.k, L, L, work);
              recalls[qi] = recall_at_k(res, gts[a].row(qi), cfg.k);
            }
          }));
        }
        for (auto &f : futs)
          f.get();
        const double elapsed_s = double(steady_now_ns() - t0) / 1e9;
        alpha_recalls[a] = std::accumulate(recalls.begin(), recalls.end(), 0.0) / double(qx.n);
        alpha_qps[a] = double(qx.n) / elapsed_s;
      }
      const double mean_r =
          (alpha_recalls[0] + alpha_recalls[1] + alpha_recalls[2] + alpha_recalls[3] + alpha_recalls[4]) / 5.0;
      if (!chosen_l && mean_r >= 0.95) {
        chosen_l = L;
        chosen_mean = mean_r;
      }
      const double diff = std::fabs(mean_r - 0.95);
      if (diff < best_diff) {
        best_diff = diff;
        closest_l = L;
        closest_mean = mean_r;
      }
      std::ostringstream line;
      line << std::fixed << std::setprecision(6) << "{\"method\":\"" << cfg.method << "\",\"L\":" << L
           << ",\"mean_recall10\":" << mean_r << ",\"recall_by_alpha\":[" << alpha_recalls[0] << ","
           << alpha_recalls[1] << "," << alpha_recalls[2] << "," << alpha_recalls[3] << "," << alpha_recalls[4]
           << "],\"qps_by_alpha\":[" << alpha_qps[0] << "," << alpha_qps[1] << "," << alpha_qps[2] << ","
           << alpha_qps[3] << "," << alpha_qps[4] << "]}";
      out << line.str() << "\n" << std::flush;
      std::cout << line.str() << "\n" << std::flush;
    }
    std::ofstream summary(cfg.out_dir + "/tune-l-5alpha-summary.json");
    summary << std::fixed << std::setprecision(6) << "{\"method\":\"" << cfg.method << "\",\"chosen_L\":" << chosen_l
            << ",\"chosen_mean_recall10\":" << chosen_mean << ",\"closest_L\":" << closest_l
            << ",\"closest_mean_recall10\":" << closest_mean
            << ",\"concurrent_query\":" << (cfg.concurrent_query ? "true" : "false") << "}\n";
    std::cout << "TUNE_5ALPHA: method=" << cfg.method << " chosen_L=" << chosen_l
              << " (" << chosen_mean << ") closest_L=" << closest_l << " (" << closest_mean << ")\n";
  }

  void run_query_only(const Config &cfg) {
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    std::array<Matrix<uint32_t>, 5> gts;
    for (size_t a = 0; a < 5; ++a)
      gts[a] = Matrix<uint32_t>(cfg.gt_dir + "/gt-" + kAlphaNames[a] + ".bin");

    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    FixedThreadPool pool(cfg.query_threads, query_cpus);
    fs::create_directories(cfg.out_dir);
    std::ofstream out(cfg.out_dir + "/query-only.jsonl");

    for (unsigned rep = 1; rep <= cfg.query_rounds; ++rep) {
      for (size_t a = 0; a < 5; ++a) {
        std::atomic<size_t> next_q{0};
        std::vector<double> lat_ms(qx.n, 0.0), rec(qx.n, 0.0);
        std::vector<uint64_t> pq_pages(cfg.query_threads, 0), topo_pages(cfg.query_threads, 0),
            coord_pages(cfg.query_threads, 0);
        std::vector<LockWaitStats> locks(cfg.query_threads);
        const uint64_t t0 = steady_now_ns();
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < cfg.query_threads; ++w) {
          futs.push_back(pool.submit([&, w](unsigned) {
            for (;;) {
              const size_t qi = next_q.fetch_add(1, std::memory_order_relaxed);
              if (qi >= qx.n)
                break;
              const uint64_t qt0 = steady_now_ns();
              QueryWork work;
              const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[a], cfg.k, cfg.L, cfg.L, work);
              lat_ms[qi] = double(steady_now_ns() - qt0) / 1e6;
              rec[qi] = recall_at_k(res, gts[a].row(qi), cfg.k);
              pq_pages[w] += work.io.read_pages[static_cast<unsigned>(File::pq)];
              topo_pages[w] += work.io.read_pages[static_cast<unsigned>(File::topology)];
              coord_pages[w] += work.io.read_pages[static_cast<unsigned>(File::coordinates)];
              locks[w].add(work.locks);
            }
          }));
        }
        for (auto &f : futs)
          f.get();
        const double elapsed_s = double(steady_now_ns() - t0) / 1e9;
        LockWaitStats agg;
        for (const auto &l : locks)
          agg.add(l);
        const double mean_lat = std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / double(qx.n);
        const double mean_rec = std::accumulate(rec.begin(), rec.end(), 0.0) / double(qx.n);
        const uint64_t sum_pq = std::accumulate(pq_pages.begin(), pq_pages.end(), uint64_t(0));
        const uint64_t sum_topo = std::accumulate(topo_pages.begin(), topo_pages.end(), uint64_t(0));
        const uint64_t sum_coord = std::accumulate(coord_pages.begin(), coord_pages.end(), uint64_t(0));
        std::ostringstream line;
        line << std::fixed << std::setprecision(4)
             << "{\"rep\":" << rep << ",\"alpha\":" << kAlphaNames[a] << ",\"L\":" << cfg.L
             << ",\"concurrent_query\":" << (cfg.concurrent_query ? "true" : "false")
             << ",\"qps\":" << (double(qx.n) / elapsed_s)
             << ",\"lat_mean_ms\":" << mean_lat << ",\"lat_p50_ms\":" << percentile(lat_ms, 0.50)
             << ",\"lat_p99_ms\":" << percentile(lat_ms, 0.99)
             << ",\"lat_p999_ms\":" << percentile(lat_ms, 0.999)
             << ",\"recall10\":" << mean_rec
             << ",\"mean_pq_pages\":" << (double(sum_pq) / double(qx.n))
             << ",\"mean_topo_pages\":" << (double(sum_topo) / double(qx.n))
             << ",\"mean_coord_pages\":" << (double(sum_coord) / double(qx.n))
             << ",\"locks\":" << format_locks_json(agg) << "}";
        out << line.str() << "\n";
        std::cout << line.str() << "\n" << std::flush;
      }
    }
  }

  void run_saturate(const Config &cfg) {
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    std::array<Matrix<uint32_t>, 5> gts;
    for (size_t a = 0; a < 5; ++a)
      gts[a] = Matrix<uint32_t>(cfg.gt_dir + "/gt-" + kAlphaNames[a] + ".bin");

    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    FixedThreadPool pool(cfg.query_threads, query_cpus);

    std::atomic<bool> measuring{false};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> seq{0};
    std::vector<std::vector<double>> lats(cfg.query_threads);
    std::vector<double> recall_sums(cfg.query_threads, 0.0);
    std::vector<uint64_t> counts(cfg.query_threads, 0), pq_pages(cfg.query_threads, 0);
    std::vector<LockWaitStats> locks(cfg.query_threads);

    std::vector<std::future<void>> futs;
    for (unsigned w = 0; w < cfg.query_threads; ++w) {
      futs.push_back(pool.submit([&, w](unsigned) {
        while (!stop.load(std::memory_order_acquire)) {
          const uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
          const size_t qi = s % qx.n;
          const size_t ai = (s / qx.n + s) % 5;
          const bool record = measuring.load(std::memory_order_acquire);
          const uint64_t qt0 = steady_now_ns();
          QueryWork work;
          const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[ai], cfg.k, cfg.L, cfg.L, work);
          const double ms = double(steady_now_ns() - qt0) / 1e6;
          if (record && !stop.load(std::memory_order_relaxed)) {
            lats[w].push_back(ms);
            recall_sums[w] += recall_at_k(res, gts[ai].row(qi), cfg.k);
            pq_pages[w] += work.io.read_pages[static_cast<unsigned>(File::pq)];
            locks[w].add(work.locks);
            ++counts[w];
          }
        }
      }));
    }

    if (cfg.warmup_sec > 0)
      std::this_thread::sleep_for(std::chrono::seconds(cfg.warmup_sec));
    const uint64_t t0 = steady_now_ns();
    measuring.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::seconds(cfg.duration_sec));
    stop.store(true, std::memory_order_release);
    const double elapsed_s = double(steady_now_ns() - t0) / 1e9;
    for (auto &f : futs)
      f.get();

    std::vector<double> all_lat;
    uint64_t total_q = 0, total_pq = 0;
    double total_rec = 0.0;
    LockWaitStats agg;
    for (unsigned w = 0; w < cfg.query_threads; ++w) {
      all_lat.insert(all_lat.end(), lats[w].begin(), lats[w].end());
      total_q += counts[w];
      total_pq += pq_pages[w];
      total_rec += recall_sums[w];
      agg.add(locks[w]);
    }
    const double qps = double(total_q) / elapsed_s;
    const double mean_lat = all_lat.empty() ? 0.0 : std::accumulate(all_lat.begin(), all_lat.end(), 0.0) / all_lat.size();

    fs::create_directories(cfg.out_dir);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"mode\":\"saturate\",\"L\":" << cfg.L << ",\"query_threads\":" << cfg.query_threads
        << ",\"elapsed_s\":" << elapsed_s << ",\"total_queries\":" << total_q
        << ",\"qps_sat\":" << qps
        << ",\"qps_25pct\":" << (0.25 * qps) << ",\"qps_50pct\":" << (0.50 * qps)
        << ",\"qps_80pct\":" << (0.80 * qps)
        << ",\"lat_mean_ms\":" << mean_lat << ",\"lat_p50_ms\":" << percentile(all_lat, 0.50)
        << ",\"lat_p99_ms\":" << percentile(all_lat, 0.99)
        << ",\"lat_p999_ms\":" << percentile(all_lat, 0.999)
        << ",\"recall10\":" << (total_q ? total_rec / double(total_q) : 0.0)
        << ",\"mean_pq_pages\":" << (total_q ? double(total_pq) / double(total_q) : 0.0)
        << ",\"peak_rss_mib\":" << peak_rss_mib()
        << ",\"locks\":" << format_locks_json(agg) << "}\n";
    std::ofstream out(cfg.out_dir + "/saturate.json");
    out << oss.str();
    std::cout << oss.str() << std::flush;
  }

  std::string round_file(const std::string &dir, const std::string &prefix, unsigned round) {
    std::ostringstream oss;
    oss << dir << "/" << prefix << "-" << std::setw(2) << std::setfill('0') << round << ".bin";
    return oss.str();
  }

  std::string r5_round_file(const std::string &dir, const std::string &prefix, unsigned round, unsigned axis) {
    std::ostringstream oss;
    oss << dir << "/" << prefix << "-" << std::setw(2) << std::setfill('0') << round << "-" << axis << ".bin";
    return oss.str();
  }

  void run_update_only(const Config &cfg) {
    pin_current_thread(parse_cpu_list(cfg.update_cpus_spec));
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    fs::create_directories(cfg.out_dir);
    std::ofstream rounds_out(cfg.out_dir + "/rounds.jsonl");

    const uint32_t base_n = index.initial_points();
    uint64_t next_tag = base_n;
    const bool is_g3 = cfg.method != "G1";

    std::unique_ptr<Matrix<float>> eval_qx, eval_qy;
    std::unique_ptr<FixedThreadPool> eval_pool;
    if (cfg.eval_L > 0 && !cfg.query_dir.empty()) {
      eval_qx = std::make_unique<Matrix<float>>(cfg.query_dir + "/x.bin");
      eval_qy = std::make_unique<Matrix<float>>(cfg.query_dir + "/y.bin");
      eval_pool = std::make_unique<FixedThreadPool>(cfg.query_threads, parse_cpu_list(cfg.update_cpus_spec));
    }

    uint64_t total_ins = 0, total_del = 0;
    double total_ins_s = 0.0, total_del_s = 0.0, total_ref_s = 0.0, total_rep_s = 0.0;
    std::array<uint64_t, 3> total_ins_read{0, 0, 0}, total_del_read{0, 0, 0};
    LockWaitStats total_locks;
    TokenBucket rate_limiter(cfg.update_rate, 1.0);
    ConcurrentHooks hooks;
    if (cfg.update_rate > 0.0 && cfg.concurrent_query) {
      hooks.acquire_update_tokens = [&](double cost) { return rate_limiter.acquire(cost, nullptr); };
      index.set_concurrent_hooks(&hooks);
    }
    const uint64_t wall_t0 = steady_now_ns();

    for (unsigned r = 1; r <= cfg.rounds; ++r) {
      LockWaitStats round_locks;
      LockStatsScope scope(&round_locks);
      double ins_s = 0.0, del_s = 0.0, ref_s = 0.0, rep_s = 0.0;
      double ins_wall_start = 0.0, ins_wall_end = 0.0, del_wall_start = 0.0, del_wall_end = 0.0;
      size_t ins_n = 0, del_n = 0;
      IOStats ins_io, del_io, ref_io, rep_io;

      if (!cfg.only_delete) {
        const std::string xpath = cfg.r5_trace ? r5_round_file(cfg.trace_dir, "insert", r, 0)
                                               : round_file(cfg.trace_dir, "x", r);
        const std::string ypath = cfg.r5_trace ? r5_round_file(cfg.trace_dir, "insert", r, 1)
                                               : round_file(cfg.trace_dir, "y", r);
        const Matrix<float> ix(xpath);
        const Matrix<float> iy(ypath);
        require(ix.n == iy.n, "insert x/y mismatch");
        ins_n = ix.n;
        rate_limiter.reset();
        ins_wall_start = wall_now_s();
        const uint64_t t0 = steady_now_ns();
        index.insert_batch(ix.data.data(), iy.data.data(), ins_n, next_tag, ins_io, cfg.update_threads);
        ins_s = double(steady_now_ns() - t0) / 1e9;
        ins_wall_end = wall_now_s();
        next_tag += ins_n;
        total_ins += ins_n;
        total_ins_s += ins_s;
        for (int f = 0; f < 3; ++f)
          total_ins_read[f] += ins_io.read_pages[f];
      }

      if (!cfg.only_insert) {
        const std::string dpath = cfg.r5_trace ? r5_round_file(cfg.trace_dir, "delete", r, 0)
                                               : round_file(cfg.trace_dir, "delete", r);
        const Matrix<uint32_t> del_tags(dpath);
        del_n = del_tags.n;
        rate_limiter.reset();
        del_wall_start = wall_now_s();
        const uint64_t t0 = steady_now_ns();
        for (size_t i = 0; i < del_n; ++i)
          require(index.erase(del_tags.data[i]), "erase tag failed: " + std::to_string(del_tags.data[i]));
        index.consolidate(del_io, cfg.update_threads);
        del_s = double(steady_now_ns() - t0) / 1e9;
        del_wall_end = wall_now_s();
        total_del += del_n;
        total_del_s += del_s;
        for (int f = 0; f < 3; ++f)
          total_del_read[f] += del_io.read_pages[f];
      }

      if (is_g3 && cfg.refresh_every > 0 && (r % cfg.refresh_every == 0)) {
        if (!cfg.only_delete) {
          const uint64_t t0 = steady_now_ns();
          index.refresh_intervals(ref_io, cfg.update_threads, cfg.refresh_min_stale);
          ref_s = double(steady_now_ns() - t0) / 1e9;
          total_ref_s += ref_s;
        }
        if (cfg.concurrent_query) {
          const uint64_t t0 = steady_now_ns();
          index.repack_pq(rep_io, 0);
          rep_s = double(steady_now_ns() - t0) / 1e9;
          total_rep_s += rep_s;
        }
      }

      total_locks.add(round_locks);

      double eval_recall = -1.0;
      double eval_pq_pages = 0.0;
      if (eval_qx && !cfg.gt_dir.empty()) {
        std::ostringstream sub;
        const uint64_t cum = cfg.only_delete ? total_del : total_ins;
        sub << cfg.gt_dir << "/" << (cfg.only_delete ? "delete-" : "insert-")
            << std::setw(6) << std::setfill('0') << cum << "/gt-0.5.bin";
        if (fs::exists(sub.str())) {
          const Matrix<uint32_t> gt(sub.str());
          std::atomic<size_t> next_q{0};
          std::vector<double> recs(eval_qx->n, 0.0);
          std::vector<uint64_t> pqs(cfg.query_threads, 0);
          std::vector<std::future<void>> futs;
          for (unsigned w = 0; w < cfg.query_threads; ++w) {
            futs.push_back(eval_pool->submit([&, w](unsigned) {
              for (;;) {
                const size_t qi = next_q.fetch_add(1, std::memory_order_relaxed);
                if (qi >= eval_qx->n)
                  break;
                QueryWork work;
                const auto res = index.search(eval_qx->row(qi), eval_qy->row(qi), 0.5f, cfg.k, cfg.eval_L, cfg.eval_L, work);
                recs[qi] = recall_at_k(res, gt.row(qi), cfg.k);
                pqs[w] += work.io.read_pages[static_cast<unsigned>(File::pq)];
              }
            }));
          }
          for (auto &f : futs)
            f.get();
          eval_recall = std::accumulate(recs.begin(), recs.end(), 0.0) / double(eval_qx->n);
          eval_pq_pages = double(std::accumulate(pqs.begin(), pqs.end(), uint64_t(0))) / double(eval_qx->n);
        }
      }

      std::ostringstream line;
      line << std::fixed << std::setprecision(4)
           << "{\"round\":" << r << ",\"method\":\"" << cfg.method << "\""
           << ",\"concurrent_query\":" << (cfg.concurrent_query ? "true" : "false")
           << ",\"target_update_rate\":" << cfg.update_rate
           << ",\"insert_count\":" << ins_n << ",\"insert_s\":" << ins_s
           << ",\"insert_pts_per_s\":" << (ins_s > 0 ? double(ins_n) / ins_s : 0.0)
           << ",\"ins_wall_start\":" << ins_wall_start << ",\"ins_wall_end\":" << ins_wall_end
           << ",\"delete_count\":" << del_n << ",\"delete_s\":" << del_s
           << ",\"delete_pts_per_s\":" << (del_s > 0 ? double(del_n) / del_s : 0.0)
           << ",\"del_wall_start\":" << del_wall_start << ",\"del_wall_end\":" << del_wall_end
           << ",\"refresh_s\":" << ref_s << ",\"repack_s\":" << rep_s
           << ",\"eval_alpha05_recall10\":" << eval_recall
           << ",\"eval_alpha05_pq_pages\":" << eval_pq_pages
           << ",\"ins_read_topo\":" << ins_io.read_pages[0] << ",\"ins_read_coord\":" << ins_io.read_pages[1]
           << ",\"ins_read_pq\":" << ins_io.read_pages[2] << ",\"ins_write_total\":"
           << (ins_io.write_pages[0] + ins_io.write_pages[1] + ins_io.write_pages[2])
           << ",\"del_read_topo\":" << del_io.read_pages[0] << ",\"del_read_coord\":" << del_io.read_pages[1]
           << ",\"del_read_pq\":" << del_io.read_pages[2] << ",\"del_write_topo\":" << del_io.write_pages[0]
           << ",\"peak_rss_mib\":" << peak_rss_mib()
           << ",\"locks\":" << format_locks_json(round_locks) << "}";
      rounds_out << line.str() << "\n" << std::flush;
      std::cout << line.str() << "\n" << std::flush;
    }

    if (cfg.update_rate > 0.0 && cfg.concurrent_query)
      index.set_concurrent_hooks(nullptr);

    const double wall_s = double(steady_now_ns() - wall_t0) / 1e9;
    const double update_total_s = total_ins_s + total_del_s + total_ref_s + total_rep_s;
    const uint64_t ins_read_tot = total_ins_read[0] + total_ins_read[1] + total_ins_read[2];
    const uint64_t del_read_tot = total_del_read[0] + total_del_read[1] + total_del_read[2];
    const uint64_t upd_read_tot = ins_read_tot + del_read_tot;
    const uint64_t total_upd = total_ins + total_del;
    const auto final_fbytes = index.backing_file_bytes();
    std::ofstream sum_out(cfg.out_dir + "/summary.json");
    sum_out << std::fixed << std::setprecision(4)
            << "{\"mode\":\"update-only\",\"method\":\"" << cfg.method << "\",\"rounds\":" << cfg.rounds
            << ",\"concurrent_query\":" << (cfg.concurrent_query ? "true" : "false")
            << ",\"target_update_rate\":" << cfg.update_rate
            << ",\"only_insert\":" << (cfg.only_insert ? "true" : "false")
            << ",\"only_delete\":" << (cfg.only_delete ? "true" : "false")
            << ",\"total_insert\":" << total_ins << ",\"total_delete\":" << total_del
            << ",\"total_insert_s\":" << total_ins_s << ",\"total_delete_s\":" << total_del_s
            << ",\"total_refresh_s\":" << total_ref_s << ",\"total_repack_s\":" << total_rep_s
            << ",\"update_total_s\":" << update_total_s << ",\"wall_s\":" << wall_s
            << ",\"insert_pts_per_s\":" << (total_ins_s > 0 ? double(total_ins) / total_ins_s : 0.0)
            << ",\"delete_pts_per_s\":" << (total_del_s > 0 ? double(total_del) / total_del_s : 0.0)
            << ",\"combined_ops_per_s\":" << (update_total_s > 0 ? double(total_upd) / update_total_s : 0.0)
            << ",\"ins_read_topo\":" << total_ins_read[0] << ",\"ins_read_coord\":" << total_ins_read[1]
            << ",\"ins_read_pq\":" << total_ins_read[2] << ",\"ins_read_total\":" << ins_read_tot
            << ",\"ins_read_pages_per_pt\":" << (total_ins ? double(ins_read_tot) / double(total_ins) : 0.0)
            << ",\"del_read_topo\":" << total_del_read[0] << ",\"del_read_coord\":" << total_del_read[1]
            << ",\"del_read_pq\":" << total_del_read[2] << ",\"del_read_total\":" << del_read_tot
            << ",\"del_read_pages_per_pt\":" << (total_del ? double(del_read_tot) / double(total_del) : 0.0)
            << ",\"total_update_read_pages\":" << upd_read_tot
            << ",\"update_read_pages_per_pt\":" << (total_upd ? double(upd_read_tot) / double(total_upd) : 0.0)
            << ",\"peak_rss_mib\":" << peak_rss_mib()
            << ",\"locks\":" << format_locks_json(total_locks) << "}\n";
  }

  struct CompletedQuery {
    uint64_t issue_ns;
    uint64_t start_ns;
    uint64_t finish_ns;
    uint32_t qi;
    uint8_t alpha_idx;
    uint8_t count;
    std::array<uint64_t, 10> top_tags{};
    uint64_t generation;
    uint64_t pq_read_pages;
    uint64_t total_read_pages;
    LockWaitStats locks;
  };

  struct CommittedPoint {
    uint32_t id;
    uint64_t tag;
    uint64_t commit_ns;
    const float *x;
    const float *y;
  };

  struct ProbeSample {
    uint64_t tag;
    uint64_t commit_ns;
    uint64_t issue_ns;
    uint64_t found_ns;
    bool found;
    unsigned attempts;
  };

  struct UpdateEvent {
    uint64_t ts_ns;
    uint32_t count;
    bool is_delete;
  };

  void run_mixed(const Config &cfg) {
    require(cfg.concurrent_query, "--mode mixed requires --concurrent-query 1");
    require(cfg.target_qps > 0.0, "--mode mixed requires --target-qps > 0");
    pin_current_thread(parse_cpu_list(cfg.update_cpus_spec));
    AioContextGuard aio;

    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    require(qx.n == qy.n && qx.n > 0, "invalid mixed query matrix");

    // Preload all round insert vectors and delete IDs into RAM so probe thread has stable pointers
    // and update thread has zero file-load pauses during measurement.
    std::vector<Matrix<float>> ins_x(cfg.rounds), ins_y(cfg.rounds);
    std::vector<Matrix<uint32_t>> del_tags(cfg.rounds);
    for (unsigned r = 1; r <= cfg.rounds; ++r) {
      ins_x[r - 1] = Matrix<float>(round_file(cfg.trace_dir, "x", r));
      ins_y[r - 1] = Matrix<float>(round_file(cfg.trace_dir, "y", r));
      del_tags[r - 1] = Matrix<uint32_t>(round_file(cfg.trace_dir, "delete", r));
      require(ins_x[r - 1].n == ins_y[r - 1].n, "round insert x/y mismatch");
    }

    // Build fast tag -> (x*, y*) table for all newly inserted points across all rounds.
    const uint64_t base_tag = index.initial_points();
    std::vector<std::pair<const float *, const float *>> inserted_vecs;
    for (unsigned r = 0; r < cfg.rounds; ++r) {
      for (size_t i = 0; i < ins_x[r].n; ++i)
        inserted_vecs.emplace_back(ins_x[r].row(i), ins_y[r].row(i));
    }

    fs::create_directories(cfg.out_dir);
    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    const auto pacer_cpus = cfg.pacer_cpus_spec.empty() ? query_cpus : parse_cpu_list(cfg.pacer_cpus_spec);
    FixedThreadPool query_pool(cfg.query_threads, query_cpus);

    // Shared telemetry collectors.
    const uint64_t t0 = steady_now_ns();
    std::atomic<bool> stop_queries{false};
    std::atomic<uint64_t> in_flight{0};
    std::atomic<uint64_t> dropped_queries{0};
    std::atomic<uint64_t> dropped_ins{0};
    std::atomic<uint64_t> dropped_del{0};
    std::atomic<int> current_phase{0};  // 1=insert, 2=delete
    constexpr uint64_t kMaxInFlight = 8192;

    // Per-worker lock-free query completion vectors (merged after query_pool.shutdown()).
    std::vector<std::vector<CompletedQuery>> worker_completed(cfg.query_threads);
    for (auto &v : worker_completed)
      v.reserve(65536);

    std::mutex event_mutex;
    std::vector<UpdateEvent> update_events;
    std::vector<uint64_t> checkpoint_ns;
    checkpoint_ns.push_back(0);  // cp 0: initial live set

    // Latest committed point tracker for freshness probing (only probes newly committed points,
    // avoiding stale backlog during delete/consolidate phases).
    std::mutex fresh_mutex;
    CommittedPoint latest_committed{};
    uint64_t latest_commit_seq = 0;
    std::mutex probe_mutex;
    std::vector<ProbeSample> probe_samples;

    // Hook point commit, exact half-batch insert wave boundary, and optional token-bucket rate limiter.
    TokenBucket rate_limiter(cfg.update_rate, 1.0);
    std::atomic<unsigned> current_round_idx{0};
    ConcurrentHooks hooks;
    if (cfg.update_rate > 0.0)
      hooks.acquire_update_tokens = [&](double cost) { return rate_limiter.acquire(cost, nullptr); };
    hooks.after_point_commit = [&](uint32_t id) {
      const uint64_t now_rel = steady_now_ns() - t0;
      const uint64_t tag = index.tag(id);
      if (tag >= base_tag && tag - base_tag < inserted_vecs.size()) {
        const auto &xy = inserted_vecs[tag - base_tag];
        std::lock_guard<std::mutex> lock(fresh_mutex);
        latest_committed = {id, tag, now_rel, xy.first, xy.second};
        ++latest_commit_seq;
      }
      {
        std::lock_guard<std::mutex> lock(event_mutex);
        update_events.push_back({now_rel, 1, false});
      }
    };
    hooks.on_insert_wave_done = [&](size_t) {
      const uint64_t now_rel = steady_now_ns() - t0;
      std::lock_guard<std::mutex> lock(event_mutex);
      checkpoint_ns.push_back(now_rel);  // cp 4*(r-1) + 1: exact half-insert
    };
    index.set_concurrent_hooks(&hooks);

    std::mutex err_mutex;
    std::exception_ptr bg_error;
    auto record_error = [&](std::exception_ptr ep) {
      std::lock_guard<std::mutex> lock(err_mutex);
      if (!bg_error)
        bg_error = ep;
      stop_queries.store(true, std::memory_order_release);
    };

    // Open-loop query pacer thread (Poisson arrivals, records scheduled issue_ns).
    std::thread pacer([&] {
      try {
        pin_current_thread(pacer_cpus);
        std::mt19937_64 rng(cfg.seed);
        std::exponential_distribution<double> exp_dist(cfg.target_qps);
        double next_sec = exp_dist(rng);
        uint64_t seq = 0;
        while (!stop_queries.load(std::memory_order_acquire)) {
          const uint64_t target_abs = t0 + static_cast<uint64_t>(next_sec * 1e9);
          for (;;) {
            if (stop_queries.load(std::memory_order_acquire))
              return;
            const uint64_t now = steady_now_ns();
            if (now >= target_abs)
              break;
            const uint64_t diff_ns = target_abs - now;
            if (diff_ns > 500000ULL)
              std::this_thread::sleep_for(std::chrono::nanoseconds(diff_ns - 200000ULL));
            else
              std::this_thread::yield();
          }
          const uint64_t issue_rel = target_abs - t0;
          const uint32_t qi = static_cast<uint32_t>(seq % qx.n);
          const uint8_t ai = static_cast<uint8_t>(seq % 5);
          ++seq;
          next_sec += exp_dist(rng);

          if (in_flight.load(std::memory_order_relaxed) >= kMaxInFlight) {
            dropped_queries.fetch_add(1, std::memory_order_relaxed);
            const int ph = current_phase.load(std::memory_order_relaxed);
            if (ph == 1)
              dropped_ins.fetch_add(1, std::memory_order_relaxed);
            else if (ph == 2)
              dropped_del.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          in_flight.fetch_add(1, std::memory_order_relaxed);
          (void) query_pool.submit([&, issue_rel, qi, ai](unsigned worker_id) {
            try {
              const uint64_t start_rel = steady_now_ns() - t0;
              QueryWork work;
              const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[ai], cfg.k, cfg.L, cfg.L, work);
              const uint64_t finish_rel = steady_now_ns() - t0;
              CompletedQuery rec{};
              rec.issue_ns = issue_rel;
              rec.start_ns = start_rel;
              rec.finish_ns = finish_rel;
              rec.qi = qi;
              rec.alpha_idx = ai;
              rec.count = static_cast<uint8_t>(std::min<size_t>(10, res.size()));
              for (size_t i = 0; i < rec.count; ++i)
                rec.top_tags[i] = res[i].tag;
              rec.generation = work.generation;
              rec.pq_read_pages = work.io.read_pages[static_cast<unsigned>(File::pq)];
              rec.total_read_pages = work.io.read_pages[0] + work.io.read_pages[1] + work.io.read_pages[2];
              rec.locks = work.locks;
              worker_completed[worker_id].push_back(rec);
            } catch (...) {
              record_error(std::current_exception());
            }
            in_flight.fetch_sub(1, std::memory_order_relaxed);
          });
        }
      } catch (...) {
        record_error(std::current_exception());
      }
    });

    // Freshness probe thread (20 probes/sec, queries freshly committed point's exact vector).
    std::thread prober([&] {
      try {
        pin_current_thread(pacer_cpus);
        AioContextGuard probe_aio;
        if (cfg.probe_qps <= 0.0)
          return;
        const uint64_t interval_ns = static_cast<uint64_t>(1e9 / cfg.probe_qps);
        uint64_t next_abs = t0 + interval_ns;
        uint64_t last_probed_seq = 0;
        while (!stop_queries.load(std::memory_order_acquire)) {
          const uint64_t now = steady_now_ns();
          if (now < next_abs) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(next_abs - now, 5000000ULL)));
            continue;
          }
          next_abs += interval_ns;
          CommittedPoint pt{};
          bool have = false;
          {
            std::lock_guard<std::mutex> lock(fresh_mutex);
            if (latest_commit_seq != last_probed_seq) {
              pt = latest_committed;
              last_probed_seq = latest_commit_seq;
              have = true;
            }
          }
          if (!have || index.deleted(pt.id))
            continue;
          const uint64_t issue_rel = steady_now_ns() - t0;
          bool found = false;
          uint64_t found_rel = 0;
          unsigned attempts = 0;
          for (unsigned a = 1; a <= 3 && !found; ++a) {
            attempts = a;
            QueryWork work;
            const auto res = index.search(pt.x, pt.y, 0.5f, cfg.k, cfg.L, cfg.L, work);
            const uint64_t done_rel = steady_now_ns() - t0;
            for (const auto &r : res) {
              if (r.tag == pt.tag) {
                found = true;
                found_rel = done_rel;
                break;
              }
            }
          }
          std::lock_guard<std::mutex> lock(probe_mutex);
          probe_samples.push_back({pt.tag, pt.commit_ns, issue_rel, found_rel, found, attempts});
        }
      } catch (...) {
        record_error(std::current_exception());
      }
    });

    // Update stream: N rounds of (insert + delete/consolidate + optional G3 periodic refresh & repack).
    std::ofstream rounds_out(cfg.out_dir + "/rounds.jsonl");
    std::ofstream events_out(cfg.out_dir + "/events.jsonl");
    auto emit_event = [&](unsigned r, const char *type, uint64_t ts0, uint64_t ts1, double w0, double w1,
                          const RssWindowResult &rss) {
      const auto fbytes = index.backing_file_bytes();
      events_out << std::fixed << std::setprecision(4)
                 << "{\"round\":" << r << ",\"type\":\"" << type << "\",\"t_start_s\":" << (double(ts0 - t0) / 1e9)
                 << ",\"t_end_s\":" << (double(ts1 - t0) / 1e9)
                 << ",\"duration_s\":" << (double(ts1 - ts0) / 1e9)
                 << ",\"wall_start\":" << w0 << ",\"wall_end\":" << w1
                 << ",\"rss_before_mib\":" << rss.before_mib << ",\"rss_peak_mib\":" << rss.peak_mib
                 << ",\"rss_after_mib\":" << rss.after_mib
                 << ",\"gen_after\":" << index.current_generation()
                 << ",\"topo_bytes\":" << fbytes[0]
                 << ",\"coord_bytes\":" << fbytes[1]
                 << ",\"pq_bytes\":" << fbytes[2] << "}\n"
                 << std::flush;
    };
    {
      const auto topo0 = index.slot_counts(File::topology);
      const auto pq0 = index.slot_counts(File::pq);
      const auto fbytes0 = index.backing_file_bytes();
      rounds_out << std::fixed << std::setprecision(4)
                 << "{\"round\":0,\"method\":\"" << cfg.method << "\",\"reclaim_slots\":"
                 << (cfg.reclaim_slots ? "true" : "false")
                 << ",\"target_qps\":" << cfg.target_qps << ",\"target_update_rate\":" << cfg.update_rate
                 << ",\"allocated_ids\":" << index.allocated() << ",\"live_ids\":" << index.live_points()
                 << ",\"reclaimed_free\":" << index.reclaimed_free_count()
                 << ",\"reclaimed_pending\":" << index.reclaimed_pending_count()
                 << ",\"reclaimed_reused\":" << index.reclaimed_reused_total()
                 << ",\"reclaimed_total\":" << index.reclaimed_total()
                 << ",\"topo_bytes\":" << fbytes0[0]
                 << ",\"coord_bytes\":" << fbytes0[1]
                 << ",\"pq_bytes\":" << fbytes0[2]
                 << ",\"topo_extent\":" << topo0.extent << ",\"topo_live\":" << topo0.live
                 << ",\"topo_reusable\":" << topo0.reusable
                 << ",\"pq_extent\":" << pq0.extent << ",\"pq_live\":" << pq0.live
                 << ",\"pq_reusable\":" << pq0.reusable
                 << ",\"rss_mib\":" << current_rss_mib() << ",\"peak_rss_mib\":" << peak_rss_mib() << "}\n"
                 << std::flush;
    }
    uint64_t next_tag = base_tag;
    const bool is_g3 = cfg.method != "G1";
    LockWaitStats total_update_locks;
    uint64_t total_ins = 0, total_del = 0;
    uint64_t total_opt_retries = 0, total_deg_retries = 0;
    double max_switch_peak_rss = 0.0, max_refresh_peak_rss = 0.0, max_repack_peak_rss = 0.0;
    double total_ins_s = 0.0, total_del_s = 0.0, total_ref_s = 0.0, total_rep_s = 0.0;
    std::array<uint64_t, 3> total_ins_read{0, 0, 0}, total_del_read{0, 0, 0};
    std::vector<std::pair<uint64_t, uint64_t>> ins_intervals, del_intervals;

    try {
      for (unsigned r = 1; r <= cfg.rounds; ++r) {
        current_round_idx.store(r, std::memory_order_release);
        LockWaitStats round_locks;
        LockStatsScope scope(&round_locks);
        IOStats ins_io, del_io, ref_io, rep_io;

        // 1. Insert batch with exact half-batch 0.5% GT checkpoint hook.
        const size_t ins_n = ins_x[r - 1].n;
        hooks.insert_wave_split = ins_n / 2;
        rate_limiter.reset();
        current_phase.store(1, std::memory_order_release);
        const double ins_wall_start = wall_now_s();
        const uint64_t ins_t0 = steady_now_ns();
        const uint64_t ins_rel_start = ins_t0 - t0;
        const double ins_rss0 = current_rss_mib();
        index.insert_batch(ins_x[r - 1].data.data(), ins_y[r - 1].data.data(), ins_n, next_tag, ins_io,
                           cfg.update_threads);
        const uint64_t ins_t1 = steady_now_ns();
        const double ins_wall_end = wall_now_s();
        const double ins_rss1 = current_rss_mib();
        emit_event(r, "insert", ins_t0, ins_t1, ins_wall_start, ins_wall_end,
                   {ins_rss0, std::max(ins_rss0, ins_rss1), ins_rss1});
        const double ins_s = double(ins_t1 - ins_t0) / 1e9;
        ins_intervals.emplace_back(ins_rel_start, ins_t1 - t0);
        next_tag += ins_n;
        {
          std::lock_guard<std::mutex> lock(event_mutex);
          checkpoint_ns.push_back(ins_t1 - t0);  // cp 4*(r-1) + 2: full insert
        }

        // 2. Soft-delete (with exact half-delete 0.5% checkpoint) + consolidate.
        const size_t del_n = del_tags[r - 1].n;
        const size_t half_del = del_n / 2;
        rate_limiter.reset();
        current_phase.store(2, std::memory_order_release);
        const double del_wall_start = wall_now_s();
        const uint64_t del_t0 = steady_now_ns();
        const uint64_t del_rel_start = del_t0 - t0;
        for (size_t i = 0; i < half_del; ++i)
          require(index.erase(del_tags[r - 1].data[i]), "mixed erase failed");
        {
          const uint64_t now_rel = steady_now_ns() - t0;
          std::lock_guard<std::mutex> lock(event_mutex);
          checkpoint_ns.push_back(now_rel);  // cp 4*(r-1) + 3: half delete
          update_events.push_back({now_rel, static_cast<uint32_t>(half_del), true});
        }
        for (size_t i = half_del; i < del_n; ++i)
          require(index.erase(del_tags[r - 1].data[i]), "mixed erase failed");
        {
          const uint64_t now_rel = steady_now_ns() - t0;
          std::lock_guard<std::mutex> lock(event_mutex);
          checkpoint_ns.push_back(now_rel);  // cp 4*(r-1) + 4: full delete
          update_events.push_back({now_rel, static_cast<uint32_t>(del_n - half_del), true});
        }
        const double sw_wall_start = wall_now_s();
        const uint64_t sw_t0 = steady_now_ns();
        RssWindowResult sw_rss;
        {
          RssPeakTracker tracker;
          index.consolidate(del_io, cfg.update_threads);
          sw_rss = tracker.stop();
        }
        const uint64_t del_t1 = steady_now_ns();
        const double del_wall_end = wall_now_s();
        emit_event(r, "delete_switch", sw_t0, del_t1, sw_wall_start, del_wall_end, sw_rss);
        max_switch_peak_rss = std::max(max_switch_peak_rss, sw_rss.peak_mib);
        const double del_s = double(del_t1 - del_t0) / 1e9;
        del_intervals.emplace_back(del_rel_start, del_t1 - t0);

        // 3. Periodic refresh + online PQ repack for G3-final / G3-lite.
        double ref_s = 0.0, rep_s = 0.0;
        RssWindowResult ref_rss, rep_rss;
        if (is_g3 && cfg.refresh_every > 0 && (r % cfg.refresh_every == 0)) {
          current_phase.store(0, std::memory_order_release);
          const double ref_w0 = wall_now_s();
          const uint64_t rt0 = steady_now_ns();
          {
            RssPeakTracker tracker;
            index.refresh_intervals(ref_io, cfg.update_threads, cfg.refresh_min_stale);
            ref_rss = tracker.stop();
          }
          const uint64_t rt1 = steady_now_ns();
          const double ref_w1 = wall_now_s();
          ref_s = double(rt1 - rt0) / 1e9;
          emit_event(r, "refresh", rt0, rt1, ref_w0, ref_w1, ref_rss);
          max_refresh_peak_rss = std::max(max_refresh_peak_rss, ref_rss.peak_mib);

          const double rep_w0 = wall_now_s();
          const uint64_t pt0 = steady_now_ns();
          {
            RssPeakTracker tracker;
            index.repack_pq(rep_io, 0);
            rep_rss = tracker.stop();
          }
          const uint64_t pt1 = steady_now_ns();
          const double rep_w1 = wall_now_s();
          rep_s = double(pt1 - pt0) / 1e9;
          emit_event(r, "repack_pq", pt0, pt1, rep_w0, rep_w1, rep_rss);
          max_repack_peak_rss = std::max(max_repack_peak_rss, rep_rss.peak_mib);
        }

        total_ins += ins_n;
        total_del += del_n;
        total_ins_s += ins_s;
        total_del_s += del_s;
        total_ref_s += ref_s;
        total_rep_s += rep_s;
        const uint64_t r_opt_ret =
            ins_io.optimistic_retries + del_io.optimistic_retries + ref_io.optimistic_retries + rep_io.optimistic_retries;
        const uint64_t r_deg_ret = ins_io.degree_reservation_retries + del_io.degree_reservation_retries +
                                   ref_io.degree_reservation_retries + rep_io.degree_reservation_retries;
        total_opt_retries += r_opt_ret;
        total_deg_retries += r_deg_ret;
        for (int f = 0; f < 3; ++f) {
          total_ins_read[f] += ins_io.read_pages[f];
          total_del_read[f] += del_io.read_pages[f];
        }
        total_update_locks.add(round_locks);
        const auto topo_slots = index.slot_counts(File::topology);
        const auto pq_slots = index.slot_counts(File::pq);
        const auto r_fbytes = index.backing_file_bytes();
        std::ostringstream line;
        line << std::fixed << std::setprecision(4)
             << "{\"round\":" << r << ",\"method\":\"" << cfg.method << "\",\"reclaim_slots\":"
             << (cfg.reclaim_slots ? "true" : "false")
             << ",\"target_qps\":" << cfg.target_qps
             << ",\"target_update_rate\":" << cfg.update_rate
             << ",\"insert_count\":" << ins_n << ",\"insert_s\":" << ins_s
             << ",\"insert_pts_per_s\":" << (double(ins_n) / ins_s)
             << ",\"ins_wall_start\":" << ins_wall_start << ",\"ins_wall_end\":" << ins_wall_end
             << ",\"delete_count\":" << del_n << ",\"delete_s\":" << del_s
             << ",\"delete_pts_per_s\":" << (double(del_n) / del_s)
             << ",\"del_wall_start\":" << del_wall_start << ",\"del_wall_end\":" << del_wall_end
             << ",\"refresh_s\":" << ref_s << ",\"repack_s\":" << rep_s
             << ",\"ins_read_topo\":" << ins_io.read_pages[0] << ",\"ins_read_coord\":" << ins_io.read_pages[1]
             << ",\"ins_read_pq\":" << ins_io.read_pages[2]
             << ",\"del_read_topo\":" << del_io.read_pages[0] << ",\"del_read_coord\":" << del_io.read_pages[1]
             << ",\"del_read_pq\":" << del_io.read_pages[2]
             << ",\"gen\":" << index.current_generation()
             << ",\"allocated_ids\":" << index.allocated() << ",\"live_ids\":" << index.live_points()
             << ",\"reclaimed_free\":" << index.reclaimed_free_count()
             << ",\"reclaimed_pending\":" << index.reclaimed_pending_count()
             << ",\"reclaimed_reused\":" << index.reclaimed_reused_total()
             << ",\"reclaimed_total\":" << index.reclaimed_total()
             << ",\"topo_bytes\":" << r_fbytes[0]
             << ",\"coord_bytes\":" << r_fbytes[1]
             << ",\"pq_bytes\":" << r_fbytes[2]
             << ",\"topo_extent\":" << topo_slots.extent << ",\"topo_live\":" << topo_slots.live
             << ",\"topo_reusable\":" << topo_slots.reusable
             << ",\"pq_extent\":" << pq_slots.extent << ",\"pq_live\":" << pq_slots.live
             << ",\"pq_reusable\":" << pq_slots.reusable
             << ",\"optimistic_retries\":" << r_opt_ret << ",\"degree_reservation_retries\":" << r_deg_ret
             << ",\"del_switch_peak_rss_mib\":" << sw_rss.peak_mib
             << ",\"refresh_peak_rss_mib\":" << ref_rss.peak_mib
             << ",\"repack_peak_rss_mib\":" << rep_rss.peak_mib
             << ",\"rss_mib\":" << current_rss_mib() << ",\"peak_rss_mib\":" << peak_rss_mib() << "}";
        rounds_out << line.str() << "\n" << std::flush;
        std::cout << line.str() << "\n" << std::flush;
      }
    } catch (...) {
      stop_queries.store(true, std::memory_order_release);
      pacer.join();
      prober.join();
      query_pool.shutdown();
      index.set_concurrent_hooks(nullptr);
      throw;
    }

    const uint64_t total_ns = steady_now_ns() - t0;
    stop_queries.store(true, std::memory_order_release);
    pacer.join();
    prober.join();
    query_pool.shutdown();
    index.set_concurrent_hooks(nullptr);
    if (bg_error)
      std::rethrow_exception(bg_error);

    std::vector<CompletedQuery> completed;
    size_t total_comp = 0;
    for (const auto &v : worker_completed)
      total_comp += v.size();
    completed.reserve(total_comp);
    for (auto &v : worker_completed) {
      completed.insert(completed.end(), v.begin(), v.end());
      v.clear();
    }

    // Optional end-of-run structural audit (used in smoke and long reclaim runs).
    std::string audit_json = "null";
    if (cfg.run_audit) {
      IOStats ignored;
      const auto graph = index.audit_topology(ignored);
      const auto history = index.positive_indegree_history();
      const uint32_t alloc = index.allocated();
      std::vector<uint32_t> indeg(alloc, 0);
      uint64_t total_edges = 0;
      uint64_t dangling_edges = 0;
      uint64_t live_nodes = 0;
      uint64_t new_zero_indeg = 0;
      for (uint32_t id = 0; id < alloc; ++id) {
        require(index.committed(id), "audit: uncommitted node");
        const bool cons = index.consolidated(id);
        require(!cons || graph[id].empty(), "audit: consolidated node has outgoing edges");
        if (!cons)
          ++live_nodes;
        std::unordered_set<uint32_t> uniq;
        for (uint32_t nb : graph[id]) {
          ++total_edges;
          if (nb >= alloc || nb == id || index.consolidated(nb) || !uniq.insert(nb).second) {
            ++dangling_edges;
            require(false, "audit: invalid/dangling edge " + std::to_string(id) + " -> " + std::to_string(nb));
          }
          ++indeg[nb];
        }
      }
      require(indeg == index.indegree_snapshot(), "audit: indegree ledger mismatch");
      for (uint32_t id = 0; id < alloc; ++id) {
        if (!index.consolidated(id) && indeg[id] == 0 && (history[id] || index.tag(id) >= index.initial_points()))
          ++new_zero_indeg;
      }
      const bool incoming_checked = (cfg.method == "G3-final");
      if (incoming_checked)
        index.audit_incoming(graph);
      std::ostringstream aoss;
      aoss << "{\"passed\":true,\"live_nodes\":" << live_nodes << ",\"edges\":" << total_edges
           << ",\"dangling_edges\":" << dangling_edges << ",\"indeg_ledger_match\":true"
           << ",\"incoming_checked\":" << (incoming_checked ? "true" : "false")
           << ",\"new_zero_indegree\":" << new_zero_indeg << "}";
      audit_json = aoss.str();
      std::cout << "AUDIT_PASS: " << audit_json << "\n" << std::flush;
    }

    // Load 0.5% GT snapshots (cp = 0 .. checkpoint_ns.size()-1) and align every query by issue_ns.
    std::vector<std::array<Matrix<uint32_t>, 5>> gt_snaps;
    const bool have_gt = !cfg.gt_dir.empty() && fs::exists(cfg.gt_dir);
    if (have_gt) {
      gt_snaps.resize(checkpoint_ns.size());
      for (size_t cp = 0; cp < checkpoint_ns.size(); ++cp) {
        std::ostringstream cp_dir;
        cp_dir << cfg.gt_dir << "/cp-" << std::setw(2) << std::setfill('0') << cp;
        for (size_t a = 0; a < 5; ++a)
          gt_snaps[cp][a] = Matrix<uint32_t>(cp_dir.str() + "/gt-" + kAlphaNames[a] + ".bin");
      }
    }

    auto nearest_cp = [&](uint64_t ts) -> size_t {
      auto it = std::lower_bound(checkpoint_ns.begin(), checkpoint_ns.end(), ts);
      if (it == checkpoint_ns.begin())
        return 0;
      if (it == checkpoint_ns.end())
        return checkpoint_ns.size() - 1;
      const size_t hi = static_cast<size_t>(it - checkpoint_ns.begin());
      const size_t lo = hi - 1;
      return (ts - checkpoint_ns[lo] <= checkpoint_ns[hi] - ts) ? lo : hi;
    };

    // Per-10-second windows.
    const uint64_t win_ns = uint64_t(cfg.window_sec) * 1000000000ULL;
    const size_t num_windows = std::max<size_t>(1, (total_ns + win_ns - 1) / win_ns);
    struct WindowAgg {
      uint64_t inserts = 0, deletes = 0;
      std::vector<double> open_lats, svc_lats;
      double recall_sum = 0.0;
      uint64_t recall_n = 0;
      LockWaitStats locks;
    };
    std::vector<WindowAgg> windows(num_windows);

    for (const auto &ev : update_events) {
      const size_t wi = std::min(num_windows - 1, static_cast<size_t>(ev.ts_ns / win_ns));
      if (ev.is_delete)
        windows[wi].deletes += ev.count;
      else
        windows[wi].inserts += ev.count;
    }

    std::vector<double> all_open_lats, all_svc_lats;
    all_open_lats.reserve(completed.size());
    all_svc_lats.reserve(completed.size());
    double all_recall_sum = 0.0;
    uint64_t all_recall_n = 0;
    uint64_t all_query_read_pages = 0;
    LockWaitStats all_query_locks;

    struct PhaseStats {
      std::vector<double> open_lats, svc_lats;
      double recall_sum = 0.0;
      uint64_t recall_n = 0;
    };
    PhaseStats ins_ph, del_ph;
    auto in_intervals = [](uint64_t ts, const std::vector<std::pair<uint64_t, uint64_t>> &iv) {
      for (const auto &p : iv)
        if (ts >= p.first && ts < p.second)
          return true;
      return false;
    };

    for (const auto &q : completed) {
      const size_t wi = std::min(num_windows - 1, static_cast<size_t>(q.issue_ns / win_ns));
      const double open_ms = double(q.finish_ns - q.issue_ns) / 1e6;
      const double svc_ms = double(q.finish_ns - q.start_ns) / 1e6;
      windows[wi].open_lats.push_back(open_ms);
      windows[wi].svc_lats.push_back(svc_ms);
      windows[wi].locks.add(q.locks);
      all_open_lats.push_back(open_ms);
      all_svc_lats.push_back(svc_ms);
      all_query_read_pages += q.total_read_pages;
      all_query_locks.add(q.locks);
      double rec_val = -1.0;
      if (have_gt) {
        const size_t cp = nearest_cp(q.issue_ns);
        rec_val = recall_at_k_tags(q.top_tags, q.count, gt_snaps[cp][q.alpha_idx].row(q.qi));
        windows[wi].recall_sum += rec_val;
        ++windows[wi].recall_n;
        all_recall_sum += rec_val;
        ++all_recall_n;
      }
      if (in_intervals(q.issue_ns, ins_intervals)) {
        ins_ph.open_lats.push_back(open_ms);
        ins_ph.svc_lats.push_back(svc_ms);
        if (rec_val >= 0.0) {
          ins_ph.recall_sum += rec_val;
          ++ins_ph.recall_n;
        }
      } else if (in_intervals(q.issue_ns, del_intervals)) {
        del_ph.open_lats.push_back(open_ms);
        del_ph.svc_lats.push_back(svc_ms);
        if (rec_val >= 0.0) {
          del_ph.recall_sum += rec_val;
          ++del_ph.recall_n;
        }
      }
    }

    std::ofstream win_out(cfg.out_dir + "/windows.jsonl");
    for (size_t wi = 0; wi < num_windows; ++wi) {
      const auto &w = windows[wi];
      const double w_sec = (wi + 1 == num_windows)
                               ? std::max(0.001, double(total_ns - wi * win_ns) / 1e9)
                               : double(cfg.window_sec);
      const double mean_open =
          w.open_lats.empty() ? 0.0 : std::accumulate(w.open_lats.begin(), w.open_lats.end(), 0.0) / w.open_lats.size();
      win_out << std::fixed << std::setprecision(4)
              << "{\"window\":" << wi << ",\"t_start_s\":" << (wi * cfg.window_sec) << ",\"duration_s\":" << w_sec
              << ",\"inserts\":" << w.inserts << ",\"deletes\":" << w.deletes
              << ",\"insert_qps\":" << (double(w.inserts) / w_sec) << ",\"delete_qps\":" << (double(w.deletes) / w_sec)
              << ",\"queries\":" << w.open_lats.size()
              << ",\"achieved_qps\":" << (double(w.open_lats.size()) / w_sec)
              << ",\"lat_mean_ms\":" << mean_open << ",\"lat_p50_ms\":" << percentile(w.open_lats, 0.50)
              << ",\"lat_p99_ms\":" << percentile(w.open_lats, 0.99)
              << ",\"lat_p999_ms\":" << percentile(w.open_lats, 0.999)
              << ",\"svc_p50_ms\":" << percentile(w.svc_lats, 0.50)
              << ",\"svc_p99_ms\":" << percentile(w.svc_lats, 0.99)
              << ",\"svc_p999_ms\":" << percentile(w.svc_lats, 0.999)
              << ",\"recall10\":" << (w.recall_n ? w.recall_sum / double(w.recall_n) : 0.0)
              << ",\"locks\":" << format_locks_json(w.locks) << "}\n";
    }

    // Freshness summary.
    std::vector<double> fresh_ms, commit_to_issue_ms, issue_to_found_ms;
    size_t first_attempt_found = 0;
    for (const auto &p : probe_samples) {
      commit_to_issue_ms.push_back(double(p.issue_ns - p.commit_ns) / 1e6);
      if (p.found) {
        fresh_ms.push_back(double(p.found_ns - p.commit_ns) / 1e6);
        issue_to_found_ms.push_back(double(p.found_ns - p.issue_ns) / 1e6);
        if (p.attempts == 1)
          ++first_attempt_found;
      }
    }
    std::ofstream fresh_out(cfg.out_dir + "/freshness.json");
    fresh_out << std::fixed << std::setprecision(4)
              << "{\"probes\":" << probe_samples.size() << ",\"found\":" << fresh_ms.size()
              << ",\"hit_rate\":"
              << (probe_samples.empty() ? 0.0 : double(fresh_ms.size()) / double(probe_samples.size()))
              << ",\"first_attempt_hit_rate\":"
              << (probe_samples.empty() ? 0.0 : double(first_attempt_found) / double(probe_samples.size()))
              << ",\"commit_to_issue_p50_ms\":" << percentile(commit_to_issue_ms, 0.50)
              << ",\"commit_to_issue_p99_ms\":" << percentile(commit_to_issue_ms, 0.99)
              << ",\"issue_to_found_p50_ms\":" << percentile(issue_to_found_ms, 0.50)
              << ",\"issue_to_found_p99_ms\":" << percentile(issue_to_found_ms, 0.99)
              << ",\"commit_to_found_p50_ms\":" << percentile(fresh_ms, 0.50)
              << ",\"commit_to_found_p95_ms\":" << percentile(fresh_ms, 0.95)
              << ",\"commit_to_found_p99_ms\":" << percentile(fresh_ms, 0.99)
              << ",\"commit_to_found_max_ms\":" << (fresh_ms.empty() ? 0.0 : *std::max_element(fresh_ms.begin(), fresh_ms.end()))
              << "}\n";

    // Overall summary + exact insert-phase & delete-phase breakdowns.
    LockWaitStats combined_locks = all_query_locks;
    combined_locks.add(total_update_locks);
    const double total_s = double(total_ns) / 1e9;
    const double update_total_s = total_ins_s + total_del_s + total_ref_s + total_rep_s;
    const double mean_open =
        all_open_lats.empty() ? 0.0 : std::accumulate(all_open_lats.begin(), all_open_lats.end(), 0.0) / all_open_lats.size();
    const double p50 = percentile(all_open_lats, 0.50);
    const double p99 = percentile(all_open_lats, 0.99);
    const double p999 = percentile(all_open_lats, 0.999);
    const double svc_p50 = percentile(all_svc_lats, 0.50);
    const double svc_p99 = percentile(all_svc_lats, 0.99);
    const double svc_p999 = percentile(all_svc_lats, 0.999);
    const uint64_t ins_read_tot = total_ins_read[0] + total_ins_read[1] + total_ins_read[2];
    const uint64_t del_read_tot = total_del_read[0] + total_del_read[1] + total_del_read[2];
    const uint64_t upd_read_tot = ins_read_tot + del_read_tot;
    const uint64_t total_upd = total_ins + total_del;

    auto format_phase_json = [&](const PhaseStats &ph, double dur_s, uint64_t dropped, uint64_t upd_pts,
                                 const std::array<uint64_t, 3> &rd) {
      const uint64_t rd_tot = rd[0] + rd[1] + rd[2];
      const double mean_o =
          ph.open_lats.empty() ? 0.0 : std::accumulate(ph.open_lats.begin(), ph.open_lats.end(), 0.0) / ph.open_lats.size();
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(4)
          << "{\"duration_s\":" << dur_s
          << ",\"completed_queries\":" << ph.open_lats.size()
          << ",\"dropped_queries\":" << dropped
          << ",\"achieved_qps\":" << (dur_s > 0.0 ? double(ph.open_lats.size()) / dur_s : 0.0)
          << ",\"lat_mean_ms\":" << mean_o
          << ",\"lat_p50_ms\":" << percentile(ph.open_lats, 0.50)
          << ",\"lat_p99_ms\":" << percentile(ph.open_lats, 0.99)
          << ",\"lat_p999_ms\":" << percentile(ph.open_lats, 0.999)
          << ",\"svc_p50_ms\":" << percentile(ph.svc_lats, 0.50)
          << ",\"svc_p99_ms\":" << percentile(ph.svc_lats, 0.99)
          << ",\"svc_p999_ms\":" << percentile(ph.svc_lats, 0.999)
          << ",\"recall10\":" << (ph.recall_n ? ph.recall_sum / double(ph.recall_n) : 0.0)
          << ",\"actual_update_pts_per_s\":" << (dur_s > 0.0 ? double(upd_pts) / dur_s : 0.0)
          << ",\"read_topo\":" << rd[0] << ",\"read_coord\":" << rd[1] << ",\"read_pq\":" << rd[2]
          << ",\"read_total\":" << rd_tot
          << ",\"read_pages_per_pt\":" << (upd_pts ? double(rd_tot) / double(upd_pts) : 0.0) << "}";
      return oss.str();
    };

    const auto final_fbytes = index.backing_file_bytes();
    std::ofstream sum_out(cfg.out_dir + "/summary.json");
    sum_out << std::fixed << std::setprecision(4)
            << "{\"method\":\"" << cfg.method << "\",\"target_qps\":" << cfg.target_qps
            << ",\"target_update_rate\":" << cfg.update_rate
            << ",\"L\":" << cfg.L << ",\"rounds\":" << cfg.rounds << ",\"total_s\":" << total_s
            << ",\"total_insert\":" << total_ins << ",\"total_delete\":" << total_del
            << ",\"total_insert_s\":" << total_ins_s << ",\"total_delete_s\":" << total_del_s
            << ",\"total_refresh_s\":" << total_ref_s << ",\"total_repack_s\":" << total_rep_s
            << ",\"update_total_s\":" << update_total_s
            << ",\"insert_pts_per_s\":" << (total_ins_s > 0 ? double(total_ins) / total_ins_s : 0.0)
            << ",\"delete_pts_per_s\":" << (total_del_s > 0 ? double(total_del) / total_del_s : 0.0)
            << ",\"combined_ops_per_s\":" << (update_total_s > 0 ? double(total_upd) / update_total_s : 0.0)
            << ",\"ins_read_topo\":" << total_ins_read[0] << ",\"ins_read_coord\":" << total_ins_read[1]
            << ",\"ins_read_pq\":" << total_ins_read[2] << ",\"ins_read_total\":" << ins_read_tot
            << ",\"ins_read_pages_per_pt\":" << (total_ins ? double(ins_read_tot) / double(total_ins) : 0.0)
            << ",\"del_read_topo\":" << total_del_read[0] << ",\"del_read_coord\":" << total_del_read[1]
            << ",\"del_read_pq\":" << total_del_read[2] << ",\"del_read_total\":" << del_read_tot
            << ",\"del_read_pages_per_pt\":" << (total_del ? double(del_read_tot) / double(total_del) : 0.0)
            << ",\"total_update_read_pages\":" << upd_read_tot
            << ",\"update_read_pages_per_pt\":" << (total_upd ? double(upd_read_tot) / double(total_upd) : 0.0)
            << ",\"total_query_read_pages\":" << all_query_read_pages
            << ",\"completed_queries\":" << completed.size() << ",\"dropped_queries\":" << dropped_queries.load()
            << ",\"achieved_qps\":" << (double(completed.size()) / total_s)
            << ",\"lat_mean_ms\":" << mean_open << ",\"lat_p50_ms\":" << p50
            << ",\"lat_p99_ms\":" << p99 << ",\"lat_p999_ms\":" << p999
            << ",\"svc_p50_ms\":" << svc_p50 << ",\"svc_p99_ms\":" << svc_p99 << ",\"svc_p999_ms\":" << svc_p999
            << ",\"insert_phase\":" << format_phase_json(ins_ph, total_ins_s, dropped_ins.load(), total_ins, total_ins_read)
            << ",\"delete_phase\":" << format_phase_json(del_ph, total_del_s, dropped_del.load(), total_del, total_del_read)
            << ",\"recall10\":" << (all_recall_n ? all_recall_sum / double(all_recall_n) : 0.0)
            << ",\"freshness_probes\":" << probe_samples.size() << ",\"freshness_found\":" << fresh_ms.size()
            << ",\"freshness_first_attempt_hit_rate\":"
            << (probe_samples.empty() ? 0.0 : double(first_attempt_found) / double(probe_samples.size()))
            << ",\"freshness_p50_ms\":" << percentile(fresh_ms, 0.50)
            << ",\"freshness_p99_ms\":" << percentile(fresh_ms, 0.99)
            << ",\"reclaim_slots\":" << (cfg.reclaim_slots ? "true" : "false")
            << ",\"allocated_ids\":" << index.allocated() << ",\"live_ids\":" << index.live_points()
            << ",\"reclaimed_total\":" << index.reclaimed_total()
            << ",\"reclaimed_reused\":" << index.reclaimed_reused_total()
            << ",\"reclaimed_free\":" << index.reclaimed_free_count()
            << ",\"reclaimed_pending\":" << index.reclaimed_pending_count()
            << ",\"topo_bytes\":" << final_fbytes[0]
            << ",\"coord_bytes\":" << final_fbytes[1]
            << ",\"pq_bytes\":" << final_fbytes[2]
            << ",\"optimistic_retries\":" << total_opt_retries
            << ",\"degree_reservation_retries\":" << total_deg_retries
            << ",\"page_version_rejects\":" << combined_locks.page_version_rejects
            << ",\"switch_peak_rss_mib\":" << max_switch_peak_rss
            << ",\"refresh_peak_rss_mib\":" << max_refresh_peak_rss
            << ",\"repack_peak_rss_mib\":" << max_repack_peak_rss
            << ",\"peak_rss_mib\":" << peak_rss_mib()
            << ",\"checkpoints\":" << checkpoint_ns.size()
            << ",\"audit\":" << audit_json
            << ",\"locks\":" << format_locks_json(combined_locks) << "}\n";
    std::cout << "MIXED_SUMMARY: achieved_qps=" << (double(completed.size()) / total_s)
              << " upd_ops_s=" << (update_total_s > 0 ? double(total_upd) / update_total_s : 0.0)
              << " lat_p50_ms=" << p50 << " lat_p99_ms=" << p99
              << " del_p99_ms=" << percentile(del_ph.open_lats, 0.99)
              << " recall10=" << (all_recall_n ? all_recall_sum / double(all_recall_n) : 0.0)
              << " dropped=" << dropped_queries.load() << "\n";
  }

  void run_open_query_only(const Config &cfg) {
    require(cfg.target_qps > 0.0, "--mode open-query-only requires --target-qps > 0");
    AioContextGuard aio;
    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    require(qx.n == qy.n && qx.n > 0, "invalid open-query-only query matrix");
    std::array<Matrix<uint32_t>, 5> gts;
    const bool have_gt = !cfg.gt_dir.empty() && fs::exists(cfg.gt_dir);
    if (have_gt) {
      for (size_t a = 0; a < 5; ++a)
        gts[a] = Matrix<uint32_t>(cfg.gt_dir + "/gt-" + kAlphaNames[a] + ".bin");
    }

    fs::create_directories(cfg.out_dir);
    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    const auto pacer_cpus = cfg.pacer_cpus_spec.empty() ? query_cpus : parse_cpu_list(cfg.pacer_cpus_spec);
    FixedThreadPool query_pool(cfg.query_threads, query_cpus);

    std::atomic<bool> measuring{false};
    std::atomic<bool> stop_queries{false};
    std::atomic<uint64_t> in_flight{0};
    std::atomic<uint64_t> dropped_queries{0};
    constexpr uint64_t kMaxInFlight = 8192;

    std::vector<std::vector<CompletedQuery>> worker_completed(cfg.query_threads);
    for (auto &v : worker_completed)
      v.reserve(65536);

    std::mutex err_mutex;
    std::exception_ptr bg_error;
    auto record_error = [&](std::exception_ptr ep) {
      std::lock_guard<std::mutex> lock(err_mutex);
      if (!bg_error)
        bg_error = ep;
      stop_queries.store(true, std::memory_order_release);
    };

    const uint64_t start_abs = steady_now_ns();
    std::atomic<uint64_t> measure_t0{0};

    std::thread pacer([&] {
      try {
        pin_current_thread(pacer_cpus);
        std::mt19937_64 rng(cfg.seed);
        std::exponential_distribution<double> exp_dist(cfg.target_qps);
        double next_sec = exp_dist(rng);
        uint64_t seq = 0;
        while (!stop_queries.load(std::memory_order_acquire)) {
          const uint64_t target_abs = start_abs + static_cast<uint64_t>(next_sec * 1e9);
          for (;;) {
            if (stop_queries.load(std::memory_order_acquire))
              return;
            const uint64_t now = steady_now_ns();
            if (now >= target_abs)
              break;
            const uint64_t diff_ns = target_abs - now;
            if (diff_ns > 500000ULL)
              std::this_thread::sleep_for(std::chrono::nanoseconds(diff_ns - 200000ULL));
            else
              std::this_thread::yield();
          }
          const bool record = measuring.load(std::memory_order_acquire);
          const uint64_t mt0 = measure_t0.load(std::memory_order_acquire);
          const uint64_t issue_rel = (record && target_abs >= mt0) ? (target_abs - mt0) : 0;
          const uint32_t qi = static_cast<uint32_t>(seq % qx.n);
          const uint8_t ai = static_cast<uint8_t>(seq % 5);
          ++seq;
          next_sec += exp_dist(rng);

          if (in_flight.load(std::memory_order_relaxed) >= kMaxInFlight) {
            if (record)
              dropped_queries.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          in_flight.fetch_add(1, std::memory_order_relaxed);
          (void) query_pool.submit([&, record, mt0, issue_rel, qi, ai](unsigned worker_id) {
            try {
              const uint64_t s_abs = steady_now_ns();
              QueryWork work;
              const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[ai], cfg.k, cfg.L, cfg.L, work);
              const uint64_t f_abs = steady_now_ns();
              if (record && !stop_queries.load(std::memory_order_relaxed)) {
                CompletedQuery rec{};
                rec.issue_ns = issue_rel;
                rec.start_ns = s_abs >= mt0 ? (s_abs - mt0) : 0;
                rec.finish_ns = f_abs >= mt0 ? (f_abs - mt0) : 0;
                rec.qi = qi;
                rec.alpha_idx = ai;
                rec.count = static_cast<uint8_t>(std::min<size_t>(10, res.size()));
                for (size_t i = 0; i < rec.count; ++i)
                  rec.top_tags[i] = res[i].tag;
                rec.generation = work.generation;
                rec.pq_read_pages = work.io.read_pages[static_cast<unsigned>(File::pq)];
                rec.locks = work.locks;
                worker_completed[worker_id].push_back(rec);
              }
            } catch (...) {
              record_error(std::current_exception());
            }
            in_flight.fetch_sub(1, std::memory_order_relaxed);
          });
        }
      } catch (...) {
        record_error(std::current_exception());
      }
    });

    if (cfg.warmup_sec > 0)
      std::this_thread::sleep_for(std::chrono::seconds(cfg.warmup_sec));
    const uint64_t mt0 = steady_now_ns();
    measure_t0.store(mt0, std::memory_order_release);
    measuring.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::seconds(cfg.duration_sec));
    const uint64_t total_ns = steady_now_ns() - mt0;
    stop_queries.store(true, std::memory_order_release);
    pacer.join();
    query_pool.shutdown();
    if (bg_error)
      std::rethrow_exception(bg_error);

    std::vector<CompletedQuery> completed;
    size_t total_comp = 0;
    for (const auto &v : worker_completed)
      total_comp += v.size();
    completed.reserve(total_comp);
    for (auto &v : worker_completed) {
      completed.insert(completed.end(), v.begin(), v.end());
      v.clear();
    }

    const uint64_t win_ns = uint64_t(cfg.window_sec) * 1000000000ULL;
    const size_t num_windows = std::max<size_t>(1, (total_ns + win_ns - 1) / win_ns);
    struct WindowAgg {
      std::vector<double> open_lats, svc_lats;
      double recall_sum = 0.0;
      uint64_t recall_n = 0;
      LockWaitStats locks;
    };
    std::vector<WindowAgg> windows(num_windows);
    std::vector<double> all_open_lats, all_svc_lats;
    all_open_lats.reserve(completed.size());
    all_svc_lats.reserve(completed.size());
    double all_recall_sum = 0.0;
    uint64_t all_recall_n = 0, total_pq = 0;
    LockWaitStats all_query_locks;

    for (const auto &q : completed) {
      const size_t wi = std::min(num_windows - 1, static_cast<size_t>(q.issue_ns / win_ns));
      const double open_ms = q.finish_ns >= q.issue_ns ? double(q.finish_ns - q.issue_ns) / 1e6 : 0.0;
      const double svc_ms = q.finish_ns >= q.start_ns ? double(q.finish_ns - q.start_ns) / 1e6 : 0.0;
      windows[wi].open_lats.push_back(open_ms);
      windows[wi].svc_lats.push_back(svc_ms);
      windows[wi].locks.add(q.locks);
      all_open_lats.push_back(open_ms);
      all_svc_lats.push_back(svc_ms);
      all_query_locks.add(q.locks);
      total_pq += q.pq_read_pages;
      if (have_gt) {
        const double rec = recall_at_k_tags(q.top_tags, q.count, gts[q.alpha_idx].row(q.qi));
        windows[wi].recall_sum += rec;
        ++windows[wi].recall_n;
        all_recall_sum += rec;
        ++all_recall_n;
      }
    }

    std::ofstream win_out(cfg.out_dir + "/windows.jsonl");
    for (size_t wi = 0; wi < num_windows; ++wi) {
      const auto &w = windows[wi];
      const double w_sec = (wi + 1 == num_windows)
                               ? std::max(0.001, double(total_ns - wi * win_ns) / 1e9)
                               : double(cfg.window_sec);
      const double mean_open =
          w.open_lats.empty() ? 0.0 : std::accumulate(w.open_lats.begin(), w.open_lats.end(), 0.0) / w.open_lats.size();
      win_out << std::fixed << std::setprecision(4)
              << "{\"window\":" << wi << ",\"t_start_s\":" << (wi * cfg.window_sec) << ",\"duration_s\":" << w_sec
              << ",\"queries\":" << w.open_lats.size()
              << ",\"achieved_qps\":" << (double(w.open_lats.size()) / w_sec)
              << ",\"lat_mean_ms\":" << mean_open << ",\"lat_p50_ms\":" << percentile(w.open_lats, 0.50)
              << ",\"lat_p99_ms\":" << percentile(w.open_lats, 0.99)
              << ",\"lat_p999_ms\":" << percentile(w.open_lats, 0.999)
              << ",\"svc_p99_ms\":" << percentile(w.svc_lats, 0.99)
              << ",\"svc_p999_ms\":" << percentile(w.svc_lats, 0.999)
              << ",\"recall10\":" << (w.recall_n ? w.recall_sum / double(w.recall_n) : 0.0)
              << ",\"locks\":" << format_locks_json(w.locks) << "}\n";
    }

    const double total_s = double(total_ns) / 1e9;
    const double mean_open =
        all_open_lats.empty() ? 0.0 : std::accumulate(all_open_lats.begin(), all_open_lats.end(), 0.0) / all_open_lats.size();
    const double p50 = percentile(all_open_lats, 0.50);
    const double p99 = percentile(all_open_lats, 0.99);
    const double p999 = percentile(all_open_lats, 0.999);
    const double svc_p99 = percentile(all_svc_lats, 0.99);
    const double svc_p999 = percentile(all_svc_lats, 0.999);
    const auto final_fbytes = index.backing_file_bytes();
    std::ofstream sum_out(cfg.out_dir + "/summary.json");
    sum_out << std::fixed << std::setprecision(4)
            << "{\"mode\":\"open-query-only\",\"target_qps\":" << cfg.target_qps
            << ",\"L\":" << cfg.L << ",\"duration_s\":" << total_s
            << ",\"completed_queries\":" << completed.size() << ",\"dropped_queries\":" << dropped_queries.load()
            << ",\"achieved_qps\":" << (double(completed.size()) / total_s)
            << ",\"lat_mean_ms\":" << mean_open << ",\"lat_p50_ms\":" << p50
            << ",\"lat_p99_ms\":" << p99 << ",\"lat_p999_ms\":" << p999
            << ",\"svc_p99_ms\":" << svc_p99 << ",\"svc_p999_ms\":" << svc_p999
            << ",\"recall10\":" << (all_recall_n ? all_recall_sum / double(all_recall_n) : 0.0)
            << ",\"mean_pq_pages\":" << (completed.empty() ? 0.0 : double(total_pq) / double(completed.size()))
            << ",\"peak_rss_mib\":" << peak_rss_mib()
            << ",\"locks\":" << format_locks_json(all_query_locks) << "}\n";
    std::cout << "OPEN_QUERY_SUMMARY: target_qps=" << cfg.target_qps
              << " achieved_qps=" << (double(completed.size()) / total_s)
              << " lat_p50_ms=" << p50 << " lat_p99_ms=" << p99 << " lat_p999_ms=" << p999
              << " recall10=" << (all_recall_n ? all_recall_sum / double(all_recall_n) : 0.0)
              << " dropped=" << dropped_queries.load() << "\n";
  }

  // Timed steady-state delete-phase probe (Requirement 6: binary search for max sustainable QPS
  // at fixed delete update rate, e.g. 60 pts/s, where delete-phase open-loop p99 <= 50 ms).
  void run_delete_probe(const Config &cfg) {
    require(cfg.concurrent_query, "--mode delete-probe requires --concurrent-query 1");
    require(cfg.target_qps > 0.0, "--mode delete-probe requires --target-qps > 0");
    require(cfg.update_rate > 0.0, "--mode delete-probe requires --update-rate > 0");
    pin_current_thread(parse_cpu_list(cfg.update_cpus_spec));
    AioContextGuard aio;

    DualUpdate index(cfg.index_dir, build_options(cfg));
    const Matrix<float> qx(cfg.query_dir + "/x.bin");
    const Matrix<float> qy(cfg.query_dir + "/y.bin");
    require(qx.n == qy.n && qx.n > 0, "invalid delete-probe query matrix");

    const std::string dpath = cfg.r5_trace ? r5_round_file(cfg.trace_dir, "delete", 1, 0)
                                           : round_file(cfg.trace_dir, "delete", 1);
    const Matrix<uint32_t> del_tags(dpath);
    require(del_tags.n > 0, "empty delete-probe trace");

    std::array<Matrix<uint32_t>, 5> gts;
    const bool have_gt = !cfg.gt_dir.empty() && fs::exists(cfg.gt_dir);
    if (have_gt) {
      for (size_t a = 0; a < 5; ++a)
        gts[a] = Matrix<uint32_t>(cfg.gt_dir + "/gt-" + kAlphaNames[a] + ".bin");
    }

    fs::create_directories(cfg.out_dir);
    const auto query_cpus = parse_cpu_list(cfg.query_cpus_spec);
    const auto pacer_cpus = cfg.pacer_cpus_spec.empty() ? query_cpus : parse_cpu_list(cfg.pacer_cpus_spec);
    FixedThreadPool query_pool(cfg.query_threads, query_cpus);

    std::atomic<bool> measuring{false};
    std::atomic<bool> stop_all{false};
    std::atomic<bool> updater_done{false};
    std::atomic<uint64_t> in_flight{0};
    std::atomic<uint64_t> dropped_queries{0};
    std::atomic<uint64_t> repair_equiv_micro{0};
    constexpr uint64_t kMaxInFlight = 8192;

    std::vector<std::vector<CompletedQuery>> worker_completed(cfg.query_threads);
    for (auto &v : worker_completed)
      v.reserve(65536);

    std::mutex err_mutex;
    std::exception_ptr bg_error;
    auto record_error = [&](std::exception_ptr ep) {
      std::lock_guard<std::mutex> lock(err_mutex);
      if (!bg_error)
        bg_error = ep;
      stop_all.store(true, std::memory_order_release);
    };

    TokenBucket rate_limiter(cfg.update_rate, 1.0);
    ConcurrentHooks hooks;
    hooks.exact_repair_pacing = true;
    hooks.acquire_update_tokens = [&](double cost) { return rate_limiter.acquire(cost, &stop_all); };
    hooks.on_repair_node_done = [&](double equiv) {
      const uint64_t micro = static_cast<uint64_t>(std::llround(equiv * 1e6));
      repair_equiv_micro.fetch_add(micro, std::memory_order_relaxed);
    };
    index.set_concurrent_hooks(&hooks);

    const uint64_t start_abs = steady_now_ns();
    std::atomic<uint64_t> measure_t0{0};
    IOStats del_io;
    LockWaitStats update_locks;

    // Paced delete/consolidate thread.
    std::thread updater([&] {
      try {
        pin_current_thread(parse_cpu_list(cfg.update_cpus_spec));
        AioContextGuard upd_aio;
        LockStatsScope scope(&update_locks);
        rate_limiter.reset();
        for (size_t i = 0; i < del_tags.n; ++i)
          require(index.erase(del_tags.data[i]), "delete-probe erase failed");
        index.consolidate(del_io, cfg.update_threads);
      } catch (...) {
        record_error(std::current_exception());
      }
      updater_done.store(true, std::memory_order_release);
    });

    // Open-loop Poisson query pacer.
    std::thread pacer([&] {
      try {
        pin_current_thread(pacer_cpus);
        std::mt19937_64 rng(cfg.seed);
        std::exponential_distribution<double> exp_dist(cfg.target_qps);
        double next_sec = exp_dist(rng);
        uint64_t seq = 0;
        while (!stop_all.load(std::memory_order_acquire)) {
          const uint64_t target_abs = start_abs + static_cast<uint64_t>(next_sec * 1e9);
          for (;;) {
            if (stop_all.load(std::memory_order_acquire))
              return;
            const uint64_t now = steady_now_ns();
            if (now >= target_abs)
              break;
            const uint64_t diff_ns = target_abs - now;
            if (diff_ns > 500000ULL)
              std::this_thread::sleep_for(std::chrono::nanoseconds(diff_ns - 200000ULL));
            else
              std::this_thread::yield();
          }
          const bool record = measuring.load(std::memory_order_acquire);
          const uint64_t mt0 = measure_t0.load(std::memory_order_acquire);
          const uint64_t issue_rel = (record && target_abs >= mt0) ? (target_abs - mt0) : 0;
          const uint32_t qi = static_cast<uint32_t>(seq % qx.n);
          const uint8_t ai = static_cast<uint8_t>(seq % 5);
          ++seq;
          next_sec += exp_dist(rng);

          if (in_flight.load(std::memory_order_relaxed) >= kMaxInFlight) {
            if (record)
              dropped_queries.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          in_flight.fetch_add(1, std::memory_order_relaxed);
          (void) query_pool.submit([&, record, mt0, issue_rel, qi, ai](unsigned worker_id) {
            try {
              const uint64_t s_abs = steady_now_ns();
              QueryWork work;
              const auto res = index.search(qx.row(qi), qy.row(qi), kAlphas[ai], cfg.k, cfg.L, cfg.L, work);
              const uint64_t f_abs = steady_now_ns();
              if (record) {
                CompletedQuery rec{};
                rec.issue_ns = issue_rel;
                rec.start_ns = s_abs >= mt0 ? (s_abs - mt0) : 0;
                rec.finish_ns = f_abs >= mt0 ? (f_abs - mt0) : 0;
                rec.qi = qi;
                rec.alpha_idx = ai;
                rec.count = static_cast<uint8_t>(std::min<size_t>(10, res.size()));
                for (size_t i = 0; i < rec.count; ++i)
                  rec.top_tags[i] = res[i].tag;
                rec.generation = work.generation;
                rec.pq_read_pages = work.io.read_pages[static_cast<unsigned>(File::pq)];
                rec.total_read_pages = work.io.read_pages[0] + work.io.read_pages[1] + work.io.read_pages[2];
                rec.locks = work.locks;
                worker_completed[worker_id].push_back(rec);
              }
            } catch (...) {
              record_error(std::current_exception());
            }
            in_flight.fetch_sub(1, std::memory_order_relaxed);
          });
        }
      } catch (...) {
        record_error(std::current_exception());
      }
    });

    // Wait until parallel_repair actually begins (skipping scan/delta startup).
    const uint64_t wait_start = steady_now_ns();
    while (repair_equiv_micro.load(std::memory_order_relaxed) == 0 &&
           !updater_done.load(std::memory_order_acquire) &&
           !stop_all.load(std::memory_order_acquire)) {
      if (steady_now_ns() - wait_start > 30000000000ULL)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    // Steady-state warmup inside parallel_repair.
    if (cfg.warmup_sec > 0 && !updater_done.load(std::memory_order_acquire))
      std::this_thread::sleep_for(std::chrono::seconds(cfg.warmup_sec));

    const double measure_wall_start = wall_now_s();
    const uint64_t mt0 = steady_now_ns();
    const uint64_t rep_start_micro = repair_equiv_micro.load(std::memory_order_relaxed);
    measure_t0.store(mt0, std::memory_order_release);
    measuring.store(true, std::memory_order_release);

    const uint64_t target_end = mt0 + uint64_t(cfg.duration_sec) * 1000000000ULL;
    bool early_finish = false;
    while (steady_now_ns() < target_end) {
      if (updater_done.load(std::memory_order_acquire)) {
        early_finish = true;
        break;
      }
      if (stop_all.load(std::memory_order_acquire))
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const uint64_t total_ns = steady_now_ns() - mt0;
    const double measure_wall_end = wall_now_s();
    const uint64_t rep_end_micro = repair_equiv_micro.load(std::memory_order_relaxed);
    measuring.store(false, std::memory_order_release);
    stop_all.store(true, std::memory_order_release);

    pacer.join();
    updater.join();
    query_pool.shutdown();
    index.set_concurrent_hooks(nullptr);
    if (bg_error)
      std::rethrow_exception(bg_error);

    std::vector<CompletedQuery> completed;
    size_t total_comp = 0;
    for (const auto &v : worker_completed)
      total_comp += v.size();
    completed.reserve(total_comp);
    for (auto &v : worker_completed) {
      completed.insert(completed.end(), v.begin(), v.end());
      v.clear();
    }

    const uint64_t win_ns = uint64_t(cfg.window_sec) * 1000000000ULL;
    const size_t num_windows = std::max<size_t>(1, (total_ns + win_ns - 1) / win_ns);
    struct WindowAgg {
      std::vector<double> open_lats, svc_lats;
      double recall_sum = 0.0;
      uint64_t recall_n = 0;
      LockWaitStats locks;
    };
    std::vector<WindowAgg> windows(num_windows);
    std::vector<double> all_open_lats, all_svc_lats;
    all_open_lats.reserve(completed.size());
    all_svc_lats.reserve(completed.size());
    double all_recall_sum = 0.0;
    uint64_t all_recall_n = 0;
    LockWaitStats all_query_locks;

    for (const auto &q : completed) {
      const size_t wi = std::min(num_windows - 1, static_cast<size_t>(q.issue_ns / win_ns));
      const double open_ms = q.finish_ns >= q.issue_ns ? double(q.finish_ns - q.issue_ns) / 1e6 : 0.0;
      const double svc_ms = q.finish_ns >= q.start_ns ? double(q.finish_ns - q.start_ns) / 1e6 : 0.0;
      windows[wi].open_lats.push_back(open_ms);
      windows[wi].svc_lats.push_back(svc_ms);
      windows[wi].locks.add(q.locks);
      all_open_lats.push_back(open_ms);
      all_svc_lats.push_back(svc_ms);
      all_query_locks.add(q.locks);
      if (have_gt) {
        const double rec = recall_at_k_tags(q.top_tags, q.count, gts[q.alpha_idx].row(q.qi));
        windows[wi].recall_sum += rec;
        ++windows[wi].recall_n;
        all_recall_sum += rec;
        ++all_recall_n;
      }
    }

    std::ofstream win_out(cfg.out_dir + "/windows.jsonl");
    for (size_t wi = 0; wi < num_windows; ++wi) {
      const auto &w = windows[wi];
      const double w_sec = (wi + 1 == num_windows)
                               ? std::max(0.001, double(total_ns - wi * win_ns) / 1e9)
                               : double(cfg.window_sec);
      win_out << std::fixed << std::setprecision(4)
              << "{\"window\":" << wi << ",\"t_start_s\":" << (wi * cfg.window_sec) << ",\"duration_s\":" << w_sec
              << ",\"queries\":" << w.open_lats.size()
              << ",\"achieved_qps\":" << (double(w.open_lats.size()) / w_sec)
              << ",\"lat_p50_ms\":" << percentile(w.open_lats, 0.50)
              << ",\"lat_p99_ms\":" << percentile(w.open_lats, 0.99)
              << ",\"lat_p999_ms\":" << percentile(w.open_lats, 0.999)
              << ",\"svc_p50_ms\":" << percentile(w.svc_lats, 0.50)
              << ",\"svc_p99_ms\":" << percentile(w.svc_lats, 0.99)
              << ",\"recall10\":" << (w.recall_n ? w.recall_sum / double(w.recall_n) : 0.0) << "}\n";
    }

    const double total_s = double(total_ns) / 1e9;
    const double rep_pts_window = double(rep_end_micro - rep_start_micro) / 1e6;
    const double rep_pts_total = double(repair_equiv_micro.load(std::memory_order_relaxed)) / 1e6;
    const double actual_del_rate = total_s > 0.0 ? rep_pts_window / total_s : 0.0;
    const uint64_t del_read_tot = del_io.read_pages[0] + del_io.read_pages[1] + del_io.read_pages[2];
    const double p50 = percentile(all_open_lats, 0.50);
    const double p99 = percentile(all_open_lats, 0.99);
    const double p999 = percentile(all_open_lats, 0.999);
    const double svc_p50 = percentile(all_svc_lats, 0.50);
    const double svc_p99 = percentile(all_svc_lats, 0.99);
    const double svc_p999 = percentile(all_svc_lats, 0.999);
    const bool sustainable =
        (p99 <= 50.0) && (dropped_queries.load() == 0) && (actual_del_rate >= 0.95 * cfg.update_rate);

    LockWaitStats combined_locks = all_query_locks;
    combined_locks.add(update_locks);
    const auto final_fbytes = index.backing_file_bytes();
    std::ofstream sum_out(cfg.out_dir + "/summary.json");
    sum_out << std::fixed << std::setprecision(4)
            << "{\"mode\":\"delete-probe\",\"method\":\"" << cfg.method << "\",\"target_qps\":" << cfg.target_qps
            << ",\"target_update_rate\":" << cfg.update_rate
            << ",\"actual_delete_pts_per_s\":" << actual_del_rate
            << ",\"early_finish\":" << (early_finish ? "true" : "false")
            << ",\"sustainable_p99_50ms\":" << (sustainable ? "true" : "false")
            << ",\"L\":" << cfg.L << ",\"duration_s\":" << total_s
            << ",\"measure_wall_start\":" << measure_wall_start << ",\"measure_wall_end\":" << measure_wall_end
            << ",\"completed_queries\":" << completed.size() << ",\"dropped_queries\":" << dropped_queries.load()
            << ",\"achieved_qps\":" << (total_s > 0.0 ? double(completed.size()) / total_s : 0.0)
            << ",\"lat_p50_ms\":" << p50 << ",\"lat_p99_ms\":" << p99 << ",\"lat_p999_ms\":" << p999
            << ",\"svc_p50_ms\":" << svc_p50 << ",\"svc_p99_ms\":" << svc_p99 << ",\"svc_p999_ms\":" << svc_p999
            << ",\"del_read_topo\":" << del_io.read_pages[0] << ",\"del_read_coord\":" << del_io.read_pages[1]
            << ",\"del_read_pq\":" << del_io.read_pages[2] << ",\"del_read_total\":" << del_read_tot
            << ",\"del_read_pages_per_pt\":" << (rep_pts_total > 0.0 ? double(del_read_tot) / rep_pts_total : 0.0)
            << ",\"del_write_pages\":" << (del_io.write_pages[0] + del_io.write_pages[1] + del_io.write_pages[2])
            << ",\"recall10\":" << (all_recall_n ? all_recall_sum / double(all_recall_n) : 0.0)
            << ",\"peak_rss_mib\":" << peak_rss_mib()
            << ",\"locks\":" << format_locks_json(combined_locks) << "}\n";
    std::cout << "DELETE_PROBE: method=" << cfg.method << " target_qps=" << cfg.target_qps
              << " achieved_qps=" << (total_s > 0.0 ? double(completed.size()) / total_s : 0.0)
              << " del_rate=" << actual_del_rate << "/" << cfg.update_rate
              << " lat_p50=" << p50 << " lat_p99=" << p99 << " svc_p99=" << svc_p99
              << " dropped=" << dropped_queries.load()
              << " sustainable=" << (sustainable ? "PASS" : "FAIL") << "\n";
  }

}  // namespace

int main(int argc, char **argv) {
  try {
    const Config cfg = parse_args(argc, argv);
    if (cfg.mode == "tune-l")
      run_tune_l(cfg);
    else if (cfg.mode == "tune-l-5alpha")
      run_tune_l_5alpha(cfg);
    else if (cfg.mode == "query-only")
      run_query_only(cfg);
    else if (cfg.mode == "open-query-only")
      run_open_query_only(cfg);
    else if (cfg.mode == "saturate")
      run_saturate(cfg);
    else if (cfg.mode == "update-only")
      run_update_only(cfg);
    else if (cfg.mode == "mixed")
      run_mixed(cfg);
    else if (cfg.mode == "delete-probe")
      run_delete_probe(cfg);
    else
      throw std::runtime_error("unknown --mode: " + cfg.mode);
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "ERROR: " << err.what() << "\n";
    return 1;
  }
}
