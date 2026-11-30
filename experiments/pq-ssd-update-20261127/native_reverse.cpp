#include "native_reverse.h"
#include "component.h"

namespace active_original {
  std::vector<Edge> reverse_prune(uint32_t source, const std::vector<uint32_t> &candidates, float *x, float *y,
                                  unsigned dx, unsigned dy, unsigned degree, unsigned angle) {
    stkq::Index index(1.f, 1.f);
    index.setBaseEmbData(x);
    index.setBaseLocData(y);
    index.setBaseEmbDim(dx);
    index.setBaseLocDim(dy);
    stkq::ComponentDEGPruneHeuristic prune(&index);
    std::vector<stkq::DEGNNDescentNeighbor> pool;
    for (auto id : candidates) {
      const auto ex = index.get_E_Dist()->compare(x + size_t(source) * dx, x + size_t(id) * dx, dx);
      const auto ey = index.get_S_Dist()->compare(y + size_t(source) * dy, y + size_t(id) * dy, dy);
      pool.emplace_back(id, ex, ey, true, -1);
    }
    std::vector<stkq::Index::DEGNeighbor> ranked;
    prune.DEG2NeighborOPT(source, degree, pool, ranked, angle);
    std::vector<Edge> result;
    for (auto &edge : ranked)
      result.push_back({edge.id_, {edge.emb_distance_, edge.geo_distance_}, std::move(edge.available_range)});
    return result;
  }
}  // namespace active_original
