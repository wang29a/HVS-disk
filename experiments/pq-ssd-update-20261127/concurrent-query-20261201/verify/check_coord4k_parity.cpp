#include "dual_update.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hvs_update;
namespace fs = std::filesystem;

namespace {

void check(bool ok, const std::string &what) {
  if (!ok)
    throw std::runtime_error("COORD4K PARITY FAILED: " + what);
}

template <typename T>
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
  const T *row(size_t i) const { return data.data() + i * d; }
};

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

std::string run_one(const fs::path &compact, const fs::path &work_dir, const Matrix<float> &ins_x,
                    const Matrix<float> &ins_y, const Matrix<float> &qx, const Matrix<float> &qy,
                    bool is_g3, unsigned coord_bytes, bool dram) {
  const fs::path dir = work_dir / "idx";
  const fs::path out_dir = work_dir / "export";
  copy_fixture(compact, dir);
  fs::remove_all(out_dir);
  fs::create_directories(out_dir);

  Options opt;
  opt.max_points = 5500;
  opt.L_ins = 80;
  opt.C_ins = 80;
  opt.degree = 40;
  opt.update_threads = 1;
  opt.exact_reprune = true;
  opt.dram = dram;
  opt.concurrent_query = true;
  opt.reclaim_slots = true;
  opt.pq_page_bytes = 4096;
  opt.coord_page_bytes = coord_bytes;
  opt.insert_simd_exact = true;
  opt.repair_simd_exact = true;
  opt.uniform_update_simd = true;
  opt.insert_batch_writes = true;
  opt.repair_parallel_plan = true;
  opt.repair_batch_writes = true;
  if (is_g3) {
    opt.acar_angle = 10;
    opt.deferred_backlinks = 1;
    opt.repair_expand_deleted_only = true;
    opt.repair_batch_reads = true;
    opt.repair_entry_reuse = true;
  }

  DualUpdate index(dir.string(), opt);
  IOStats io;
  index.insert_batch(ins_x.data.data(), ins_y.data.data(), 150, 5000, io, 1);
  for (uint64_t t = 100; t < 160; ++t)
    check(index.erase(t), "erase r1 failed");
  index.consolidate(io, 1);
  if (is_g3)
    index.refresh_intervals(io, 1, 1);
  index.insert_batch(ins_x.row(150), ins_y.row(150), 100, 5150, io, 1);
  for (uint64_t t = 200; t < 240; ++t)
    check(index.erase(t), "erase r2 failed");
  index.consolidate(io, 1);

  uint64_t g_hash = 14695981039346656037ULL;
  uint64_t c_hash = 14695981039346656037ULL;
  uint64_t p_hash = 14695981039346656037ULL;
  if (dram) {
    index.export_image(File::topology, (out_dir / "graph.pages").string());
    index.export_image(File::coordinates, (out_dir / "coordinates.pages").string());
    index.export_image(File::pq, (out_dir / "pq.pages").string());
    g_hash = fnv1a_file(out_dir / "graph.pages");
    c_hash = fnv1a_file(out_dir / "coordinates.pages");
    p_hash = fnv1a_file(out_dir / "pq.pages");
  } else {
    IOStats a_io;
    const auto graph = index.audit_topology(a_io);
    for (uint32_t id = 0; id < graph.size(); ++id) {
      const uint32_t deg = static_cast<uint32_t>(graph[id].size());
      g_hash = fnv1a_bytes(&deg, sizeof(deg), g_hash);
      if (!graph[id].empty())
        g_hash = fnv1a_bytes(graph[id].data(), graph[id].size() * sizeof(uint32_t), g_hash);
    }
    for (uint32_t id = 0; id < index.allocated(); id += 17) {
      if (!index.consolidated(id)) {
        const auto xy = index.copy_coordinates_for_audit(id, a_io);
        c_hash = fnv1a_bytes(xy.data(), xy.size() * sizeof(float), c_hash);
      }
    }
  }
  const auto entries = index.entries();
  const uint64_t e_hash = fnv1a_bytes(entries.data(), entries.size() * sizeof(uint32_t));

  uint64_t q_hash = 14695981039346656037ULL;
  const float alphas[5] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
  for (unsigned qi = 0; qi < 40; ++qi) {
    QueryWork w;
    const auto res = index.search(qx.row(qi), qy.row(qi), alphas[qi % 5], 10, 64, 64, w);
    for (const auto &r : res) {
      q_hash = fnv1a_bytes(&r.tag, sizeof(r.tag), q_hash);
      q_hash = fnv1a_bytes(&r.distance, sizeof(r.distance), q_hash);
    }
  }
  std::ostringstream oss;
  oss << std::hex << "graph=" << g_hash << " coords=" << c_hash << " pq=" << p_hash
      << " entries=" << e_hash << " queries=" << q_hash;
  return oss.str();
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: check_coord4k_parity SMALL_FIXTURE_ROOT WORK_DIR\n";
    return 2;
  }
  try {
    const fs::path small_root = argv[1];
    const fs::path work_root = argv[2];
    const fs::path compact = small_root / "compact";
    const Matrix<float> ins_x((small_root / "insert-x.bin").string());
    const Matrix<float> ins_y((small_root / "insert-y.bin").string());
    const Matrix<float> qx((small_root / "report/x.bin").string());
    const Matrix<float> qy((small_root / "report/y.bin").string());

    for (bool dram : {true, false}) {
      for (bool is_g3 : {false, true}) {
        const std::string tag = std::string(is_g3 ? "G3-final" : "G1") + "-" + (dram ? "DRAM" : "DISK");
        const auto h8 = run_one(compact, work_root / (tag + "-8k"), ins_x, ins_y, qx, qy, is_g3, 8192, dram);
        const auto h4 = run_one(compact, work_root / (tag + "-4k"), ins_x, ins_y, qx, qy, is_g3, 4096, dram);
        std::cout << "[" << tag << "] 8KiB: " << h8 << "\n";
        std::cout << "[" << tag << "] 4KiB: " << h4 << "\n";
        check(h8 == h4, tag + " 4KiB vs 8KiB byte-for-byte MISMATCH!");
        std::cout << "[PASS] " << tag << " coord_page_bytes=4096 vs 8192 EXACT BYTE-FOR-BYTE PARITY!\n" << std::flush;
      }
    }
    std::cout << "ALL COORD4K PARITY CHECKS PASSED.\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
