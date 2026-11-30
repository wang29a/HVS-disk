#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace active_original {
  struct Edge {
    uint32_t id;
    std::pair<float, float> distance;
    std::vector<std::pair<float, float>> ranges;
  };
  std::vector<Edge> reverse_prune(uint32_t source, const std::vector<uint32_t> &candidates, float *x, float *y,
                                  unsigned dx, unsigned dy, unsigned degree, unsigned angle);
}  // namespace active_original
