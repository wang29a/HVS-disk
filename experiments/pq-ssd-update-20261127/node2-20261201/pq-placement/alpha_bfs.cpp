#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc != 6)
    throw std::runtime_error("usage: alpha_bfs index.meta graph.pages alpha-low alpha-high order.u32");
  uint32_t metadata[8];
  std::ifstream meta(argv[1], std::ios::binary);
  meta.read(reinterpret_cast<char *>(metadata), sizeof(metadata));
  const auto n = metadata[0], entries = metadata[7];
  if (!meta || !n || metadata[3] != 40 || metadata[4] != 2 || metadata[5] != 25 ||
      metadata[6] != 0 || !entries || entries > 2040)
    throw std::runtime_error("expected compact Merge-2 topology and valid entries");
  const auto low = std::stoul(argv[3]), high = std::stoul(argv[4]);
  if (low > high || high > 100)
    throw std::runtime_error("invalid alpha band");
  const uint64_t bytes = ((uint64_t(n) + 24) / 25) * 8192;
  const int file = open(argv[2], O_RDONLY);
  struct stat fs{};
  if (file < 0 || fstat(file, &fs) || uint64_t(fs.st_size) != bytes)
    throw std::runtime_error("incorrect topology length");
  const auto *graph = static_cast<const uint8_t *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, file, 0));
  if (graph == MAP_FAILED)
    throw std::runtime_error("cannot map topology");
  std::vector<bool> seen(n);
  std::vector<uint32_t> order;
  order.reserve(n);
  auto visit = [&](uint32_t id) {
    if (id >= n)
      throw std::runtime_error("invalid node ID");
    if (!seen[id]) {
      seen[id] = true;
      order.push_back(id);
    }
  };
  for (unsigned i = 0; i < entries; ++i) {
    uint32_t id;
    if (!meta.read(reinterpret_cast<char *>(&id), sizeof(id)))
      throw std::runtime_error("short entry table");
    visit(id);
  }
  size_t head = 0;
  auto drain = [&] {
    while (head < order.size()) {
      const auto id = order[head++];
      const auto *row = graph + uint64_t(id / 25) * 8192 + (id % 25) * 324;
      uint32_t degree;
      std::memcpy(&degree, row, sizeof(degree));
      if (degree > 40)
        throw std::runtime_error("invalid node degree");
      for (unsigned j = 0; j < degree; ++j) {
        const auto *edge = row + 4 + 8*j;
        const auto hit = [&](unsigned k) { return edge[k+1] && edge[k] <= high && low <= edge[k+1]; };
        if ((low == 0 && high == 100) || hit(4) || hit(6)) {
          uint32_t neighbor;
          std::memcpy(&neighbor, edge, sizeof(neighbor));
          visit(neighbor);
        }
      }
    }
  };
  drain();
  const size_t reachable = order.size();
  for (uint32_t root = 0; root < n; ++root)
    if (!seen[root]) {
      visit(root);
      drain();
    }
  std::ofstream out(argv[5], std::ios::binary);
  out.write(reinterpret_cast<const char *>(order.data()), n * sizeof(uint32_t));
  if (!out)
    throw std::runtime_error("cannot write alpha BFS order");
  std::cout << reachable << '\n';
  munmap(const_cast<uint8_t *>(graph), bytes);
  close(file);
}
