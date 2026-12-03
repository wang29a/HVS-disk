#pragma once

#include "page_versions.h"
#include <cstring>
#include <utility>
#include <vector>

namespace hvs_update::concurrent {

  struct PhysicalRead {
    uint64_t page;
    unsigned char *destination;
  };

  struct ReadCounts {
    size_t staged_pages;
    size_t media_pages;
  };

  // Read using an already-pinned slot vector (keeps slot leases alive through submit completion).
  template<typename Submit>
  ReadCounts read_pinned_slots(const std::vector<PageSlots::Ref> &slots,
                               const std::vector<unsigned char *> &destinations, size_t bytes, Submit &&submit) {
    if (slots.size() != destinations.size())
      throw std::invalid_argument("query slot and destination counts differ");
    std::vector<PhysicalRead> requests;
    requests.reserve(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      if (auto staged = slots[i]->staged()) {
        if (staged->size != bytes)
          throw std::invalid_argument("staged page length differs from page format");
        std::memcpy(destinations[i], staged->bytes.get(), bytes);
      } else {
        requests.push_back({slots[i]->position(), destinations[i]});
      }
    }
    if (!requests.empty())
      std::forward<Submit>(submit)(std::as_const(requests));
    return {slots.size() - requests.size(), requests.size()};
  }

  // Submit has the same synchronous completion boundary as PageStore's
  // read_many. The slot leases stay alive through the last I/O completion.
  template<typename Submit>
  ReadCounts read_published_pages(const PageVersions::QueryView &view, PageFile file,
                                  const std::vector<uint64_t> &logical,
                                  const std::vector<unsigned char *> &destinations, size_t bytes, Submit &&submit) {
    if (logical.size() != destinations.size())
      throw std::invalid_argument("query page and destination counts differ");
    auto slots = view.pages(file, logical);
    return read_pinned_slots(slots, destinations, bytes, std::forward<Submit>(submit));
  }

}  // namespace hvs_update::concurrent
