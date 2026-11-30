#pragma once
#include "neighbor.h"
#include <functional>
#include <utility>
#include <vector>

namespace hvs_update {
  using DistancePair = std::pair<float, float>;
  using PairDistance = std::function<DistancePair(uint32_t, uint32_t)>;
  struct PruneCounts {
    uint64_t candidates = 0, interval_solves = 0;
  };
  // Both components are rooted L2. A nonzero ACAR angle enables the original
  // first-layer forward/reverse scan and later-layer angle test.
  std::vector<pipeann::DEGNeighbor> prune_detailed(std::vector<pipeann::NeighborH> candidates, unsigned degree,
                                                   const PairDistance &distance, unsigned acar_angle = 0,
                                                   PruneCounts *counts = nullptr);
  std::vector<pipeann::DEGNeighbor> prune_active_backlinks(std::vector<pipeann::NeighborH> candidates, unsigned degree,
                                                           const PairDistance &distance, unsigned acar_angle);
  float active_l2(const float *a, const float *b, unsigned dimensions);
  std::vector<uint32_t> prune(std::vector<pipeann::NeighborH> candidates, unsigned degree,
                              const PairDistance &distance);
}  // namespace hvs_update
