#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc != 5)
    throw std::runtime_error("usage: greedy graph.pages bfs-order.u32 nodes output.u32");
  const uint32_t count = std::stoul(argv[3]);
  const auto nbytes = ((uint64_t(count) + 24) / 25) * 8192;
  const int file = open(argv[1], O_RDONLY);
  struct stat stat{};
  if (file < 0 || fstat(file, &stat) || uint64_t(stat.st_size) != nbytes)
    throw std::runtime_error("invalid Merge-2 graph size");
  const auto *graph = static_cast<const uint32_t *>(mmap(nullptr, nbytes, PROT_READ, MAP_PRIVATE, file, 0));
  if (graph == MAP_FAILED)
    throw std::runtime_error("cannot map topology");
  std::vector<uint32_t> seed(count);
  std::ifstream seeds(argv[2], std::ios::binary);
  seeds.read(reinterpret_cast<char *>(seed.data()), count * sizeof(uint32_t));
  if (!seeds)
    throw std::runtime_error("invalid BFS seed list");
  std::vector<uint32_t> output, round(count), votes(count);
  std::vector<bool> used(count);
  output.reserve(count);
  uint32_t head = 0;
  for (uint32_t page = 1; output.size() < count; ++page) {
    std::vector<std::pair<uint32_t, uint32_t>> frontier;
    for (unsigned slot = 0; slot < 32 && output.size() < count; ++slot) {
      uint32_t node = count;
      while (!frontier.empty()) {
        std::pop_heap(frontier.begin(), frontier.end());
        const auto [score, inverted] = frontier.back();
        frontier.pop_back();
        const uint32_t candidate = count - inverted;
        if (!used[candidate] && score == votes[candidate]) {
          node = candidate;
          break;
        }
      }
      if (node == count) {
        while (head < seed.size() && used.at(seed[head]))
          ++head;
        node = seed.at(head++);
      }
      used.at(node) = true;
      output.push_back(node);
      const auto *row = graph + uint64_t(node / 25) * 2048 + (node % 25) * 81;
      if (row[0] > 40)
        throw std::runtime_error("invalid topology degree");
      for (uint32_t k = 0; k < row[0]; ++k) {
        const uint32_t neighbor = row[1 + 2*k];
        if (used.at(neighbor))
          continue;
        if (round[neighbor] != page) {
          round[neighbor] = page;
          votes[neighbor] = 0;
        }
        frontier.emplace_back(++votes[neighbor], count - neighbor);
        std::push_heap(frontier.begin(), frontier.end());
      }
    }
  }
  std::ofstream result(argv[4], std::ios::binary);
  result.write(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(uint32_t));
  if (!result)
    throw std::runtime_error("cannot write graph order");
  munmap(const_cast<uint32_t *>(graph), nbytes);
  close(file);
}
