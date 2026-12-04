#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

  constexpr size_t page_bytes = 8192, record_bytes = 324, per_page = 25, degree = 40;

  void require(bool test, const char *error) {
    if (!test)
      throw std::runtime_error(error);
  }

  class Mapped {
   public:
    explicit Mapped(const std::filesystem::path &path) {
      const int fd = open(path.c_str(), O_RDONLY);
      require(fd >= 0, "open input");
      struct stat file_info{};
      const bool valid = fstat(fd, &file_info) == 0 && file_info.st_size > 0;
      if (!valid) {
        close(fd);
        throw std::runtime_error("input file extent");
      }
      size_ = file_info.st_size;
      auto *mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      require(mapped != MAP_FAILED, "map input");
      data_ = static_cast<const uint8_t *>(mapped);
    }
    Mapped(const Mapped &) = delete;
    Mapped &operator=(const Mapped &) = delete;
    ~Mapped() {
      munmap(const_cast<uint8_t *>(data_), size_);
    }
    size_t size() const {
      return size_;
    }
    const uint8_t *data() const {
      return data_;
    }

   private:
    size_t size_;
    const uint8_t *data_;
  };

  uint32_t u32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
  }

  const uint8_t *topology_row(const Mapped &graph, uint32_t id) {
    return graph.data() + (id / per_page) * page_bytes + (id % per_page) * record_bytes;
  }

  void run(const std::filesystem::path &directory, const std::filesystem::path &deletions) {
    const Mapped meta(directory / "index.meta"), graph(directory / "graph.pages"), trace(deletions);
    require(meta.size() == page_bytes && u32(meta.data() + 12) == degree && u32(meta.data() + 16) == 2 &&
                u32(meta.data() + 20) == per_page,
            "expected the R40 Merge-2 image");
    const auto nodes = u32(meta.data());
    require(graph.size() == (uint64_t(nodes) + per_page - 1) / per_page * page_bytes,
            "topology extent differs from its header");
    require(trace.size() >= 8 && u32(trace.data() + 4) == 1 && trace.size() == 8 + uint64_t(u32(trace.data())) * 4,
            "delete IDs must be an n-by-one uint32 matrix");
    std::vector<uint8_t> dead(nodes), affected(nodes), outgoing_live(nodes);
    for (size_t i = 8; i < trace.size(); i += 4) {
      const auto id = u32(trace.data() + i);
      require(id < nodes && !dead[id], "invalid delete ID");
      dead[id] = true;
    }
    auto visit = [&](uint32_t id, auto &&fn) {
      const auto *row = topology_row(graph, id);
      const auto count = u32(row);
      require(count <= degree, "out degree exceeds page layout");
      for (unsigned i = 0; i < count; ++i) {
        const auto target = u32(row + 4 + 8 * i);
        require(target < nodes && target != id, "invalid adjacency");
        fn(target);
      }
    };
    std::vector<uint32_t> indegree(nodes), live_indegree(nodes);
    for (uint32_t source = 0; source < nodes; ++source) {
      visit(source, [&](uint32_t target) {
        ++indegree[target];
        if (!dead[source]) {
          ++live_indegree[target];
          affected[source] |= dead[target];
          outgoing_live[source] += !dead[target];
        }
      });
    }
    std::vector<uint64_t> offsets(nodes + 1);
    for (uint32_t id = 0; id < nodes; ++id)
      offsets[id + 1] = offsets[id] + (affected[id] ? live_indegree[id] : 0);
    std::vector<uint32_t> incoming(offsets.back()), fill(nodes);
    for (uint32_t source = 0; source < nodes; ++source) {
      if (!dead[source])
        visit(source, [&](uint32_t target) {
          if (affected[target])
            incoming[offsets[target] + fill[target]++] = source;
        });
    }
    std::array<uint64_t, 3> counts{};
    std::array<std::array<uint64_t, 3>, 3> origins{};
    using Degrees = std::array<std::vector<uint32_t>, 3>;
    Degrees physical, surviving;
    std::vector<uint32_t> seen(nodes);
    for (uint32_t node = 0; node < nodes; ++node) {
      if (!affected[node])
        continue;
      const auto out = outgoing_live[node];
      const unsigned tier = indegree[node] && out >= degree * 2 / 3 ? 0 : indegree[node] && out >= degree / 2 ? 1 : 2;
      ++counts[tier];
      physical[tier].push_back(indegree[node]);
      surviving[tier].push_back(live_indegree[node]);
      auto add = [&](uint32_t candidate, unsigned source) {
        if (candidate != node && !dead[candidate] && seen[candidate] != node + 1) {
          seen[candidate] = node + 1;
          ++origins[tier][source];
        }
      };
      visit(node, [&](uint32_t candidate) { add(candidate, 0); });
      for (size_t i = offsets[node]; i < offsets[node + 1]; ++i)
        add(incoming[i], 1);
      if (tier)
        visit(node, [&](uint32_t old) {
          if (dead[old])
            visit(old, [&](uint32_t candidate) { add(candidate, 2); });
        });
    }
    auto quantiles = [](std::vector<uint32_t> &values) {
      std::sort(values.begin(), values.end());
      std::cout << '[';
      for (const unsigned p : {50, 90, 99, 100}) {
        if (p != 50)
          std::cout << ',';
        if (values.empty())
          std::cout << "null";
        else
          std::cout << values[(uint64_t(values.size()) * p + 99) / 100 - 1];
      }
      std::cout << ']';
    };
    std::cout << "{\"points\":" << nodes << ",\"tiers\":[";
    for (size_t i = 0; i < counts.size(); ++i) {
      if (i)
        std::cout << ',';
      std::cout << "{\"nodes\":" << counts[i] << ",\"origins\":[" << origins[i][0] << ',' << origins[i][1] << ','
                << origins[i][2] << "],\"physical_indegree\":";
      quantiles(physical[i]);
      std::cout << ",\"surviving_indegree\":";
      quantiles(surviving[i]);
      std::cout << '}';
    }
    std::cout << "]}\n";
  }

  void compare_ranges(const std::filesystem::path &left, const std::filesystem::path &right) {
    const Mapped a(left / "graph.pages"), b(right / "graph.pages");
    const Mapped am(left / "index.meta"), bm(right / "index.meta");
    const auto nodes = u32(am.data());
    require(am.size() == page_bytes && bm.size() == page_bytes && u32(bm.data()) == nodes &&
                u32(am.data() + 12) == degree && u32(bm.data() + 12) == degree && u32(am.data() + 16) == 2 &&
                u32(bm.data() + 16) == 2 && u32(am.data() + 20) == per_page && u32(bm.data() + 20) == per_page,
            "range comparison requires two R40 Merge-2 graphs with the same extent");
    require(a.size() == b.size() && a.size() == (uint64_t(nodes) + per_page - 1) / per_page * page_bytes,
            "range comparison topology extent differs");
    struct Row {
      uint32_t id;
      unsigned width;
      std::array<uint8_t, 5> active;
    };
    auto row = [&](const Mapped &graph, uint32_t source, std::array<Row, degree> &rows) {
      const auto *p = topology_row(graph, source);
      const auto n = u32(p);
      require(n <= degree, "invalid degree in range comparison");
      for (unsigned i = 0; i < n; ++i) {
        const auto *record = p + 4 + i * 8;
        const auto id = u32(record);
        require(id != source && id < nodes, "invalid range-comparison edge");
        const auto *m = record + 4;
        rows[i] = {id, unsigned(m[1] - m[0] + m[3] - m[2]), {}};
        for (unsigned j = 0; j < 5; ++j) {
          const unsigned x = 10 + 20 * j;
          rows[i].active[j] = (m[1] && m[0] <= x && x <= m[1]) || (m[3] && m[2] <= x && x <= m[3]);
        }
      }
      std::sort(rows.begin(), rows.begin() + n, [](const Row &x, const Row &y) { return x.id < y.id; });
      return n;
    };
    struct Sample {
      uint64_t edges = 0, total_width = 0;
      std::array<uint64_t, 5> active{};
      void add(const Row &edge) {
        ++edges;
        total_width += edge.width;
        for (unsigned j = 0; j < 5; ++j)
          active[j] += edge.active[j];
      }
    };
    Sample common_a, common_b, only_a, only_b;
    std::array<uint64_t, 3> difference{};
    std::array<Row, degree> rows_a, rows_b;
    for (uint32_t source = 0; source < nodes; ++source) {
      const auto na = row(a, source, rows_a), nb = row(b, source, rows_b);
      unsigned i = 0, j = 0;
      while (i < na || j < nb) {
        if (j == nb || (i < na && rows_a[i].id < rows_b[j].id)) {
          only_a.add(rows_a[i++]);
        } else if (i == na || rows_b[j].id < rows_a[i].id) {
          only_b.add(rows_b[j++]);
        } else {
          common_a.add(rows_a[i]);
          common_b.add(rows_b[j]);
          ++difference[rows_b[j].width < rows_a[i].width ? 0 : rows_b[j].width == rows_a[i].width ? 1 : 2];
          ++i;
          ++j;
        }
      }
    }
    auto print = [](const char *name, const Sample &s) {
      std::cout << "\"" << name << "\":{\"edges\":" << s.edges << ",\"width_sum\":" << s.total_width
                << ",\"active_edges\":[";
      for (unsigned j = 0; j < s.active.size(); ++j)
        std::cout << (j ? "," : "") << s.active[j];
      std::cout << "]}";
    };
    std::cout << '{';
    print("g1_shared", common_a);
    std::cout << ',';
    print("g3_shared", common_b);
    std::cout << ',';
    print("g1_only", only_a);
    std::cout << ',';
    print("g3_only", only_b);
    std::cout << ",\"shared_narrower_same_wider\":[" << difference[0] << ',' << difference[1] << ',' << difference[2]
              << "]}\n";
  }

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 4 && std::string(argv[1]) == "ranges") {
      compare_ranges(argv[2], argv[3]);
    } else {
      require(argc == 3, "usage: candidate_sources IMAGE DELETE_IDS, or candidate_sources ranges G1 G3");
      run(argv[1], argv[2]);
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
