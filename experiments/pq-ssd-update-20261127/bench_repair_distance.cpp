#include "implementation/repair_distance.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
  constexpr unsigned dims = 512, stride = dims * 2;
  constexpr unsigned pairs = 2048, repetitions = 64, rounds = 7;
  using Kernel = float (*)(const float *, const float *, unsigned);

  [[gnu::noinline]] float current(const float *a, const float *b, unsigned count) {
    return hvs_update::repair_distance::scalar(a, b, count);
  }

  [[gnu::noinline]] float simd(const float *a, const float *b, unsigned count) {
    return hvs_update::repair_distance::avx512(a, b, count);
  }

  struct Result {
    double ns_per_space;
    double checksum;
  };

  Result time_kernel(Kernel fn, const std::vector<float> &x, const std::vector<float> &y) {
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    for (unsigned repeat = 0; repeat < repetitions; ++repeat) {
      for (unsigned p = 0; p < pairs; ++p) {
        const float *a = x.data() + p * stride, *b = y.data() + p * stride;
        sum += fn(a, b, dims);
        sum += fn(a + dims, b + dims, dims);
      }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return {std::chrono::duration<double, std::nano>(elapsed).count() / (2 * pairs * repetitions), sum};
  }

  void load(std::istream &input, std::vector<float> &vectors, unsigned nodes, std::mt19937 &rng) {
    for (unsigned p = 0; p < pairs; ++p) {
      const auto id = rng() % nodes;
      input.seekg(std::streamoff(id) * stride * sizeof(float));
      input.read(reinterpret_cast<char *>(vectors.data() + p * stride), stride * sizeof(float));
      if (!input)
        throw std::runtime_error("cannot read headerless Laion coordinate sample");
    }
  }
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    throw std::runtime_error("usage: bench-repair-distance COORDINATES NODE_COUNT");
  std::ifstream input(argv[1], std::ios::binary);
  const unsigned nodes = std::stoul(argv[2]);
  std::mt19937 rng(20261130);
  std::vector<float> x(pairs * stride), y(pairs * stride);
  load(input, x, nodes, rng);
  load(input, y, nodes, rng);

  unsigned different = 0;
  float max_abs = 0;
  for (unsigned i = 0; i < x.size(); i += dims) {
    const auto a = current(x.data() + i, y.data() + i, dims);
    const auto b = simd(x.data() + i, y.data() + i, dims);
    different += a != b;
    max_abs = std::max(max_abs, std::abs(a - b));
  }
  for (unsigned dim = 0; dim < 64; ++dim) {
    const auto a = current(x.data() + 1, y.data() + 1, dim);
    const auto b = simd(x.data() + 1, y.data() + 1, dim);
    if (std::abs(a - b) > 1e-6f * std::max(1.f, a))
      throw std::runtime_error("SIMD dimension tail differs from scalar");
  }
  const auto warm_current = time_kernel(current, x, y);
  const auto warm_simd = time_kernel(simd, x, y);
  std::cout << std::setprecision(12) << "{\"pairs\":" << pairs << ",\"repetitions\":" << repetitions
            << ",\"dimensions\":" << dims << ",\"seed\":20261130,\"different\":" << different
            << ",\"max_abs_difference\":" << max_abs << ",\"warm_checksums\":[" << warm_current.checksum << ','
            << warm_simd.checksum << "],\"rounds\":[";
  for (unsigned i = 0; i < rounds; ++i) {
    const auto first = time_kernel(i % 2 ? simd : current, x, y);
    const auto second = time_kernel(i % 2 ? current : simd, x, y);
    const auto a = i % 2 ? second : first;
    const auto b = i % 2 ? first : second;
    std::cout << (i ? "," : "") << "{\"scalar_ns\":" << a.ns_per_space << ",\"simd_ns\":" << b.ns_per_space
              << ",\"scalar_checksum\":" << a.checksum << ",\"simd_checksum\":" << b.checksum << '}';
  }
  std::cout << "]}\n";
}
