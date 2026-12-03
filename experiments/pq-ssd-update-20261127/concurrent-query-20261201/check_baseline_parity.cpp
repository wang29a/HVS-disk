#include "dual_update.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hvs_update;
namespace fs = std::filesystem;

namespace {
  void check(bool ok, const std::string &what) {
    if (!ok)
      throw std::runtime_error(what);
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

  void copy_fixture(const fs::path &src_dir, const fs::path &dst_dir) {
    fs::remove_all(dst_dir);
    fs::create_directories(dst_dir);
    for (const auto &entry : fs::directory_iterator(src_dir)) {
      if (entry.is_regular_file())
        fs::copy_file(entry.path(), dst_dir / entry.path().filename(), fs::copy_options::overwrite_existing);
    }
  }
}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "usage: check_baseline_parity SMALL_FIXTURE_ROOT WORK_DIR OUT_TXT\n";
    return 2;
  }
  try {
    const fs::path small_root = argv[1];
    const fs::path work_root = argv[2];
    const std::string out_txt = argv[3];
    const fs::path dir = work_root / "baseline-st";
    copy_fixture(small_root / "compact", dir);

    const Matrix<float> ins_x((small_root / "insert-x.bin").string());
    const Matrix<float> ins_y((small_root / "insert-y.bin").string());
    const Matrix<float> qx((small_root / "report/x.bin").string());
    const Matrix<float> qy((small_root / "report/y.bin").string());

    Options opt;
    opt.max_points = 7000;
    opt.L_ins = 100;
    opt.C_ins = 100;
    opt.degree = 40;
    opt.update_threads = 4;
    opt.exact_reprune = true;
    opt.dram = true;
    opt.acar_angle = 10;
    opt.report_delete_indegree = true;
    opt.pq_page_bytes = 8192;

    DualUpdate index(dir.string(), opt);
    IOStats io;
    index.insert_batch(ins_x.data.data(), ins_y.data.data(), 200, 5000, io, 1);
    for (uint32_t id = 0; id < 50; ++id)
      check(index.erase(id), "baseline erase failed");
    index.consolidate(io, 1);

    const fs::path out_dir = work_root / "baseline-out";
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

    std::ofstream out(out_txt);
    out << std::hex << "graph=" << g_hash << "\ncoords=" << c_hash << "\npq=" << p_hash
        << "\nentries=" << ent_hash << "\nqueries=" << qhash << "\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << err.what() << "\n";
    return 1;
  }
}
