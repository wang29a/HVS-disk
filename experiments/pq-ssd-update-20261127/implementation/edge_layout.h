#pragma once

#include "deg_prune.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace hvs_update {
  using PackedRanges = std::array<uint8_t, 4>;

  struct Edge {
    uint32_t id;
    PackedRanges ranges{};
    DistancePair distance{};
  };

  inline PackedRanges merge_two(const std::vector<std::pair<float, float>> &ranges) {
    std::vector<std::pair<uint8_t, uint8_t>> quantized;
    for (auto range : ranges) {
      if (!std::isfinite(range.first) || !std::isfinite(range.second) || range.first < 0 || range.second > 1 ||
          range.first > range.second)
        throw std::runtime_error("invalid floating point alpha interval");
      const auto low = uint8_t(std::floor(double(range.first) * 100));
      const auto high = uint8_t(std::ceil(double(range.second) * 100));
      quantized.emplace_back(low, high || low ? high : 1);
    }
    std::sort(quantized.begin(), quantized.end());
    for (size_t k = 1; k < quantized.size();) {
      auto &previous = quantized[k - 1];
      if (previous.second < quantized[k].first) {
        ++k;
        continue;
      }
      previous.second = std::max(previous.second, quantized[k].second);
      quantized.erase(quantized.begin() + k);
    }
    while (quantized.size() > 2) {
      size_t best = 0;
      for (size_t j = 1; j + 1 < quantized.size(); ++j)
        if (quantized[j + 1].first - quantized[j].second < quantized[best + 1].first - quantized[best].second)
          best = j;
      quantized[best].second = quantized[best + 1].second;
      quantized.erase(quantized.begin() + best + 1);
    }
    PackedRanges out{};
    for (size_t j = 0; j < quantized.size(); ++j) {
      out[2 * j] = quantized[j].first;
      out[2 * j + 1] = quantized[j].second;
    }
    return out;
  }

  inline bool valid_ranges(const PackedRanges &ranges) {
    return ranges[0] <= ranges[1] && ranges[1] <= 100 && ranges[2] <= ranges[3] && ranges[3] <= 100 &&
           (!ranges[3] || (ranges[1] && ranges[1] <= ranges[2]));
  }

  inline bool active_at(const PackedRanges &ranges, float alpha) {
    const float value = 100.f * alpha;
    return (ranges[1] && ranges[0] <= value && value <= ranges[1]) ||
           (ranges[3] && ranges[2] <= value && value <= ranges[3]);
  }
}  // namespace hvs_update
