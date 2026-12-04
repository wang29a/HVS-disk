#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr unsigned page_bytes = 8192;
constexpr unsigned degree = 40;
constexpr unsigned row_bytes = 4 + 8 * degree;
constexpr unsigned per_page = page_bytes / row_bytes;

void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

template <class T> T read(std::istream &in) {
  T value{};
  require(bool(in.read(reinterpret_cast<char *>(&value), sizeof(T))), "truncated float graph");
  return value;
}

std::array<uint8_t, 4> merge_ranges(std::istream &in, uint32_t count,
                                    std::vector<std::pair<float, float>> &raw,
                                    std::vector<std::pair<int, int>> &merged) {
  require(count <= 1024, "invalid interval count");
  raw.clear();
  merged.clear();
  for (uint32_t i = 0; i < count; ++i) {
    const float lo = read<float>(in), hi = read<float>(in);
    require(0 <= lo && lo <= hi && hi <= 1, "invalid alpha interval");
    raw.emplace_back(lo, hi);
  }
  std::sort(raw.begin(), raw.end());
  for (const auto &interval : raw) {
    const int lo = std::floor(double(interval.first) * 100);
    int hi = std::ceil(double(interval.second) * 100);
    if (!hi)
      hi = 1;
    if (!merged.empty() && merged.back().second >= lo)
      merged.back().second = std::max(merged.back().second, hi);
    else
      merged.emplace_back(lo, hi);
  }
  while (merged.size() > 2) {
    size_t best = 0;
    for (size_t i = 1; i + 1 < merged.size(); ++i)
      if (merged[i+1].first - merged[i].second < merged[best+1].first - merged[best].second)
        best = i;
    merged[best].second = merged[best+1].second;
    merged.erase(merged.begin()+best+1);
  }
  std::array<uint8_t, 4> result{};
  for (size_t i = 0; i < merged.size(); ++i) {
    result[2*i] = uint8_t(merged[i].first);
    result[2*i+1] = uint8_t(merged[i].second);
  }
  return result;
}
}

int main(int argc, char **argv) {
  try {
    require(argc == 5, "usage: pack_full_merge2 float-graph input-meta graph.pages index.meta");
    std::array<char, page_bytes> meta{};
    std::ifstream meta_in(argv[2], std::ios::binary);
    require(bool(meta_in.read(meta.data(), meta.size())) && meta_in.peek() == EOF, "invalid metadata size");
    std::array<uint32_t,4> dims{};
    std::memcpy(dims.data(), meta.data(), sizeof(dims));
    require(dims[0] && dims[1] && dims[2] && dims[3] == degree, "unexpected source geometry");
    const uint32_t slots = 2;
    const uint64_t rows = per_page;
    std::memcpy(meta.data()+16, &slots, sizeof(slots));
    std::memcpy(meta.data()+20, &rows, sizeof(rows));

    std::vector<char> input_buffer(1 << 20), output_buffer(1 << 20);
    std::ifstream in;
    std::ofstream out;
    in.rdbuf()->pubsetbuf(input_buffer.data(), input_buffer.size());
    out.rdbuf()->pubsetbuf(output_buffer.data(), output_buffer.size());
    in.open(argv[1], std::ios::binary);
    out.open(argv[3], std::ios::binary);
    require(bool(in) && bool(out), "cannot open B graph");
    require(read<uint64_t>(in)==dims[0] && read<uint32_t>(in)==dims[1] && read<uint32_t>(in)==dims[2],
            "float graph header differs from metadata");
    std::array<char,page_bytes> page{};
    std::vector<std::pair<float,float>> raw;
    std::vector<std::pair<int,int>> merged;
    raw.reserve(16);
    merged.reserve(16);
    uint64_t edges = 0;
    for (uint32_t id=0; id<dims[0]; ++id) {
      const uint32_t count = read<uint32_t>(in);
      require(count <= degree, "degree exceeds limit");
      edges += count;
      auto *row = page.data() + (id%per_page) * row_bytes;
      std::memcpy(row, &count, sizeof(count));
      for (uint32_t i=0; i<count; ++i) {
        const uint32_t target = read<uint32_t>(in);
        require(target < dims[0] && target != id, "invalid float graph edge");
        const auto ranges = merge_ranges(in, read<uint32_t>(in), raw, merged);
        std::memcpy(row+4+i*8, &target, sizeof(target));
        std::memcpy(row+8+i*8, ranges.data(), ranges.size());
      }
      if ((id+1)%per_page==0 || id+1==dims[0]) {
        require(bool(out.write(page.data(), page.size())), "write graph page failed");
        page.fill(0);
      }
    }
    require(in.peek()==EOF, "trailing float graph bytes");
    out.close();
    require(bool(out), "close graph output failed");
    std::ofstream meta_out(argv[4], std::ios::binary);
    require(bool(meta_out.write(meta.data(), meta.size())), "write metadata failed");
    std::cout << "{\"nodes\":" << dims[0] << ",\"edges\":" << edges << "}\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
