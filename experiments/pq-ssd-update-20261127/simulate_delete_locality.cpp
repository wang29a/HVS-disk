#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint64_t page_bytes = 8192;

void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename T> std::vector<T> read_binary(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  check(bool(input), "cannot open simulation input");
  const auto end = input.tellg();
  check(end >= 0 && uint64_t(end) % sizeof(T) == 0, "invalid input size");
  std::vector<T> data(uint64_t(end) / sizeof(T));
  input.seekg(0);
  input.read(reinterpret_cast<char *>(data.data()), end);
  check(bool(input), "cannot read simulation input");
  return data;
}

struct VectorIds {
  const uint32_t *begin_;
  const uint32_t *end_;
  const uint32_t *begin() const { return begin_; }
  const uint32_t *end() const { return end_; }
};

struct Trace {
  struct Row {
    uint32_t offset = 0, count = 0;
  };
  std::vector<uint32_t> data;
  std::vector<Row> rows;
  uint32_t vector_bytes;

  explicit Trace(const std::string &path)
      : data(read_binary<uint32_t>(path)), vector_bytes(0) {
    check(data.size() >= 5 && std::memcmp(data.data(), "HVSRLOC1", 8) == 0,
          "unexpected coordinate trace");
    const uint32_t n = data[2], count = data[4];
    vector_bytes = data[3];
    check(n && count && count <= n && vector_bytes &&
              page_bytes % vector_bytes == 0,
          "invalid trace geometry");
    check(data.size() <= std::numeric_limits<uint32_t>::max(),
          "trace offset exceeds uint32");
    rows.resize(n);
    size_t cursor = 5;
    for (uint32_t i = 0; i < count; ++i) {
      check(cursor + 2 <= data.size(), "truncated trace header");
      const uint32_t id = data[cursor++], size = data[cursor++];
      check(id < n && !rows[id].offset && cursor + size <= data.size(),
            "bad trace row");
      rows[id] = { uint32_t(cursor), size };
      const auto first = data.begin() + cursor;
      const auto last = first + size;
      std::sort(first, last);
      if (size)
        check(*(last - 1) < n && std::adjacent_find(first, last) == last &&
                  std::binary_search(first, last, id),
              "invalid repair coordinate IDs");
      cursor += size;
    }
    check(cursor == data.size(), "trailing coordinate trace records");
  }

  VectorIds operator[](uint32_t id) const {
    const auto row = rows[id];
    return { data.data() + row.offset, data.data() + row.offset + row.count };
  }
};

struct Topology {
  static constexpr uint32_t degree = 40;
  static constexpr uint32_t record_bytes = 4 + 8 * degree;
  static constexpr uint32_t per_page = page_bytes / record_bytes;
  std::vector<uint8_t> data;
  uint32_t n;
  explicit Topology(const std::string &path, uint32_t count)
      : data(read_binary<uint8_t>(path)), n(count) {
    check(data.size() == ((n + per_page - 1) / per_page) * page_bytes,
          "incorrect packed topology length");
  }

  template <class Visit> void neighbors(uint32_t id, Visit visit) const {
    const auto *row = data.data() + uint64_t(id / per_page) * page_bytes +
                      (id % per_page) * record_bytes;
    uint32_t count;
    std::memcpy(&count, row, sizeof(count));
    check(count <= degree, "invalid stored degree");
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t v;
      std::memcpy(&v, row + 4 + 8 * i, sizeof(v));
      check(v < n && v != id, "invalid topology edge");
      visit(v);
    }
  }
};

struct Extents {
  uint64_t pages = 0, runs = 0;
};

struct PhysicalLayout {
  const std::vector<uint32_t> *rank;
  uint32_t per_page;
  std::vector<uint32_t> scratch;
  std::vector<uint8_t> globally_needed, globally_used;

  PhysicalLayout(uint32_t n, uint32_t records,
                 const std::vector<uint32_t> *order)
      : rank(order), per_page(records),
        globally_needed((n + records - 1) / records),
        globally_used(globally_needed.size()) {}

  Extents group(const std::vector<uint32_t> &vectors,
                std::vector<uint8_t> &global) {
    scratch.clear();
    for (auto id : vectors) {
      const auto page = (rank ? (*rank)[id] : id) / per_page;
      scratch.push_back(page);
    }
    std::sort(scratch.begin(), scratch.end());
    const auto end = std::unique(scratch.begin(), scratch.end());
    Extents result;
    uint32_t previous = std::numeric_limits<uint32_t>::max();
    for (auto it = scratch.begin(); it != end; ++it) {
      const auto page = *it;
      global[page] = true;
      ++result.pages;
      result.runs += previous == std::numeric_limits<uint32_t>::max() ||
                     page != previous + 1;
      previous = page;
    }
    return result;
  }
};

struct Grouper {
  const std::string method, mode;
  const unsigned budget;
  const std::vector<uint32_t> &rank;
  uint64_t limit;
  std::vector<uint8_t> needed_mark, used_mark;
  std::vector<uint32_t> needed, used;
  PhysicalLayout id, bfs;
  std::ostream &groups;
  uint32_t first = 0, last = 0, repair_count = 0, group_id = 0;

  Grouper(std::string algorithm, std::string strategy, unsigned mib,
          uint32_t vector_bytes, const std::vector<uint32_t> &positions,
          std::ostream &output)
      : method(std::move(algorithm)), mode(std::move(strategy)), budget(mib),
        rank(positions), limit((uint64_t(budget) << 20) / vector_bytes),
        needed_mark(rank.size()), used_mark(rank.size()),
        id(rank.size(), page_bytes / vector_bytes, nullptr),
        bfs(rank.size(), page_bytes / vector_bytes, &rank), groups(output) {}

  void add(uint32_t source, VectorIds envelope, VectorIds actual) {
    uint64_t added = 0;
    for (auto v : envelope)
      added += !needed_mark[v];
    if (needed.size() + added > limit && repair_count)
      finish();
    if (!repair_count)
      first = rank[source];
    last = rank[source];
    ++repair_count;
    for (auto v : envelope)
      if (!needed_mark[v]) {
        needed_mark[v] = true;
        needed.push_back(v);
      }
    for (auto v : actual) {
      check(needed_mark[v],
            "topology envelope did not cover a consumed coordinate");
      if (!used_mark[v]) {
        used_mark[v] = true;
        used.push_back(v);
      }
    }
    check(needed.size() <= limit,
          "one repair exceeds the vector payload budget");
  }

  void finish() {
    if (!repair_count)
      return;
    auto inside = [&](const std::vector<uint32_t> &vectors) {
      return std::count_if(vectors.begin(), vectors.end(), [&](uint32_t node) {
        return first <= rank[node] && rank[node] <= last;
      });
    };
    const auto id_pages = id.group(needed, id.globally_needed);
    const auto bfs_pages = bfs.group(needed, bfs.globally_needed);
    const auto id_used = id.group(used, id.globally_used);
    const auto bfs_used = bfs.group(used, bfs.globally_used);
    groups << method << '\t' << mode << '\t' << budget << '\t' << ++group_id
           << '\t' << first << '\t' << last << '\t' << repair_count << '\t'
           << needed.size() << '\t' << inside(needed) << '\t' << used.size()
           << '\t' << inside(used) << '\t' << id_pages.pages << '\t'
           << id_pages.runs << '\t' << bfs_pages.pages << '\t' << bfs_pages.runs
           << '\t' << id_used.pages << '\t' << id_used.runs << '\t'
           << bfs_used.pages << '\t' << bfs_used.runs << '\n';
    for (auto v : needed)
      needed_mark[v] = false;
    for (auto v : used)
      used_mark[v] = false;
    needed.clear();
    used.clear();
    repair_count = 0;
  }

  void write_global(std::ostream &output) {
    finish();
    auto count = [](const auto &used) {
      return std::count(used.begin(), used.end(), uint8_t(1));
    };
    output << method << '\t' << mode << '\t' << budget << '\t'
           << count(id.globally_needed) << '\t' << count(bfs.globally_needed)
           << '\t' << count(id.globally_used) << '\t'
           << count(bfs.globally_used) << '\n';
  }
};

void simulate(const Trace &trace, const std::string &method,
              const std::vector<uint32_t> &rank,
              const std::vector<uint32_t> &order, const Topology &topology,
              const std::vector<uint8_t> &dead, std::ostream &groups,
              std::ostream &global) {
  std::vector<Grouper> exact, envelope;
  for (unsigned budget : { 512, 1024, 2048 }) {
    exact.emplace_back(method, "actual", budget, trace.vector_bytes, rank,
                       groups);
    if (method == "active")
      envelope.emplace_back(method, "envelope", budget, trace.vector_bytes,
                            rank, groups);
  }
  std::vector<std::vector<uint32_t> > incoming;
  if (!envelope.empty()) {
    incoming.resize(rank.size());
    for (uint32_t id = 0; id < rank.size(); ++id)
      topology.neighbors(id, [&](auto v) { incoming[v].push_back(id); });
  }
  std::vector<uint32_t> marked(rank.size()), needed;
  uint32_t generation = 0;
  for (auto source : order) {
    if (!trace.rows[source].offset)
      continue;
    check(!dead[source], "repair source belongs to deletion set");
    const auto actual = trace[source];
    for (auto &g : exact)
      g.add(source, actual, actual);
    if (envelope.empty())
      continue;
    ++generation;
    needed.clear();
    auto add = [&](uint32_t id) {
      if (marked[id] != generation) {
        marked[id] = generation;
        needed.push_back(id);
      }
    };
    add(source);
    unsigned live_out = 0;
    topology.neighbors(source, [&](auto v) {
      live_out += !dead[v];
      add(v);
    });
    for (auto v : incoming[source])
      if (!dead[v])
        add(v);
    if (incoming[source].empty() || live_out < Topology::degree * 2 / 3)
      topology.neighbors(source, [&](auto parent) {
        topology.neighbors(parent, [&](auto v) {
          if (!dead[v])
            add(v);
        });
      });
    for (auto v : actual)
      check(marked[v] == generation,
            "ACTIVE topology envelope missed an exact vector");
    const VectorIds all{ needed.data(), needed.data() + needed.size() };
    for (auto &g : envelope)
      g.add(source, all, actual);
  }
  for (auto &g : exact)
    g.write_global(global);
  for (auto &g : envelope)
    g.write_global(global);
}
} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 7, "usage: simulate-layout topology bfs-rank deletions "
                     "deg.trace active.trace groups.tsv");
    const auto rank = read_binary<uint32_t>(argv[2]);
    std::vector<uint32_t> order(rank.size(),
                                std::numeric_limits<uint32_t>::max());
    for (uint32_t id = 0; id < rank.size(); ++id) {
      check(rank[id] < rank.size() &&
                order[rank[id]] == std::numeric_limits<uint32_t>::max(),
            "BFS ranks do not form a permutation");
      order[rank[id]] = id;
    }
    const auto deleted = read_binary<uint32_t>(argv[3]);
    check(deleted.size() >= 2 && deleted[0] + uint64_t(2) == deleted.size() &&
              deleted[1] == 1,
          "invalid deletion matrix");
    std::vector<uint8_t> dead(rank.size());
    for (auto it = deleted.begin() + 2; it != deleted.end(); ++it) {
      check(*it < rank.size() && !dead[*it], "invalid deletion ID");
      dead[*it] = true;
    }
    const Topology topo(argv[1], rank.size());
    const Trace deg(argv[4]), active(argv[5]);
    check(deg.rows.size() == rank.size() && active.rows.size() == rank.size() &&
              active.vector_bytes == deg.vector_bytes,
          "trace and layout dimensions disagree");
    std::ofstream groups(argv[6]), unique(std::string(argv[6]) + ".unique");
    check(bool(groups) && bool(unique), "cannot write simulation outputs");
    groups << "method\tgrouping\tbudget_mib\tgroup\tfirst_bfs\tlast_"
              "bfs\trepairs\tneeded_vectors\tinside_vectors"
              "\tused_vectors\tused_inside_vectors\tid_pages\tid_runs\tbfs_"
              "pages\tbfs_runs"
              "\tid_used_pages\tid_used_runs\tbfs_used_pages\tbfs_used_runs\n";
    unique << "method\tgrouping\tbudget_mib\tid_pages\tbfs_pages\tid_used_"
              "pages\tbfs_used_pages\n";
    simulate(deg, "deg", rank, order, topo, dead, groups, unique);
    simulate(active, "active", rank, order, topo, dead, groups, unique);
    check(bool(groups) && bool(unique), "simulation output write failed");
    return 0;
  }
  catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
