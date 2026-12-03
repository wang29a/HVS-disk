#include "page_reads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unistd.h>

using namespace hvs_update::concurrent;

namespace {

  constexpr size_t page_bytes = 8192;

  void check(bool ok, const char *what) {
    if (!ok)
      throw std::runtime_error(what);
  }

  // The production allocator manages references and locations only. Payloads in
  // this fixture occupy physical pages on the supplied filesystem.
  class TestPages {
   public:
    explicit TestPages(const std::filesystem::path &directory, size_t length = page_bytes) : length_(length) {
      auto pattern = (directory / "page-versions-test.XXXXXX").string();
      fd_ = mkstemp(pattern.data());
      if (fd_ < 0)
        throw std::system_error(errno, std::generic_category(), "mkstemp");
      if (unlink(pattern.c_str())) {
        const int err = errno;
        close(fd_);
        throw std::system_error(err, std::generic_category(), "unlink fixture");
      }
    }
    ~TestPages() {
      close(fd_);
    }
    TestPages(const TestPages &) = delete;
    TestPages &operator=(const TestPages &) = delete;

    PageSlots::Ref stage(unsigned char byte) {
      std::vector<unsigned char> raw(length_, byte);
      return slots.acquire(PageSlots::make_staged_buffer(raw.data(), raw.size(), length_));
    }

    PageSlots::Ref stage_only(unsigned char byte) const {
      std::vector<unsigned char> raw(length_, byte);
      return PageSlots::acquire_staged_only(PageSlots::make_staged_buffer(raw.data(), raw.size(), length_));
    }

    void flush(const PageSlots::Ref &slot) {
      const auto payload = slot->staged();
      check(bool(payload), "missing test payload");
      const auto bytes = pwrite(fd_, payload->bytes.get(), payload->size, offset(*slot));
      check(bytes == static_cast<ssize_t>(length_), "incomplete test write");
      slot->mark_written(payload);
    }

    PageSlots::Ref write(unsigned char byte) {
      auto slot = stage(byte);
      flush(slot);
      return slot;
    }

    bool matches(const PageSlots::Ref &slot, unsigned char byte) const {
      if (auto staged = slot->staged()) {
        const auto *data = staged->bytes.get();
        return staged->size == length_ && std::all_of(data, data + staged->size, [=](auto b) { return b == byte; });
      }
      std::vector<unsigned char> page(length_);
      const auto bytes = pread(fd_, page.data(), page.size(), offset(*slot));
      check(bytes == static_cast<ssize_t>(page.size()), "incomplete test read");
      return std::all_of(page.begin(), page.end(), [=](auto b) { return b == byte; });
    }

    bool matches(const PageVersions::QueryView &view, PageFile file, uint64_t logical, unsigned char byte,
                 bool staged) const {
      std::vector<unsigned char> page(length_);
      const auto counts = read_published_pages(
          view, file, {logical}, {page.data()}, page.size(), [&](const std::vector<PhysicalRead> &requests) {
            for (const auto &request : requests) {
              const auto bytes = pread(fd_, request.destination, length_, static_cast<off_t>(request.page * length_));
              check(bytes == static_cast<ssize_t>(length_), "incomplete resolved test read");
            }
          });
      return counts.staged_pages == size_t(staged) && counts.media_pages == size_t(!staged) &&
             std::all_of(page.begin(), page.end(), [=](auto b) { return b == byte; });
    }

    PageSlots slots;

   private:
    off_t offset(const PageSlots::Slot &slot) const {
      return static_cast<off_t>(slot.position() * length_);
    }
    int fd_;
    size_t length_;
  };

  std::shared_ptr<const Navigation> navigation(uint32_t entry, float center,
                                               std::shared_ptr<const std::vector<uint32_t>> positions) {
    return std::make_shared<const Navigation>(Navigation{{entry}, {center}, {-center}, std::move(positions)});
  }

  void point_commit(const std::filesystem::path &directory) {
    TestPages topology(directory), coords(directory), pq(directory, 4096);
    auto positions = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{0, 1});
    PageVersions versions({topology.write(1)}, {coords.write(21)}, {pq.write(11)}, navigation(0, 1, positions), 1);

    // Version check test: publish_page must reject stale or equal page versions.
    check(versions.publish_page(0, PageFile::coordinates, 1, 2, coords.stage_only(22)), "coord page v2 publish");
    check(!versions.publish_page(0, PageFile::coordinates, 1, 2, coords.stage_only(99)), "duplicate version rejected");
    check(!versions.publish_page(0, PageFile::coordinates, 1, 1, coords.stage_only(98)), "stale version rejected");
    check(coords.matches(versions.pin(), PageFile::coordinates, 1, 22, true), "unflushed coord page visible");

    // Flush staged-only coord page to physical slot.
    auto coord_disk = coords.write(22);
    check(versions.replace_flushed(0, PageFile::coordinates, 1, 2, coord_disk), "replace_flushed coord page");
    check(coords.matches(versions.pin(), PageFile::coordinates, 1, 22, false), "flushed coord page readable");

    std::promise<void> pinned, committed;
    auto continue_read = committed.get_future();
    std::exception_ptr reader_error;
    std::atomic<bool> visible{false};
    std::thread reader([&] {
      const auto view = versions.pin();
      const auto page_before = view.pages(PageFile::topology, {0}).at(0);
      const auto code_before = view.pages(PageFile::pq, {0}).at(0);
      pinned.set_value();
      continue_read.wait();
      try {
        check(visible.load(std::memory_order_acquire), "extent became visible before point commit");
        check(view.generation() == 0 && view.visible_extent() == 2, "point changed batch generation");
        check(view.navigation().entries.at(0) == 0, "paused query changed its entry");
        check(topology.matches(page_before, 1) && pq.matches(code_before, 11),
              "publication overwrote a page being read");
        check(topology.matches(view, PageFile::topology, 0, 2, false) && pq.matches(view, PageFile::pq, 0, 12, false),
              "resumed query could not see committed payloads");
      } catch (...) {
        reader_error = std::current_exception();
      }
    });
    pinned.get_future().wait();
    std::exception_ptr writer_error;
    try {
      auto stale = versions.draft();
      auto graph_ref = topology.stage(2);
      auto pq_ref = pq.stage(12);
      auto before = versions.pin();
      check(before.visible_extent() == 1 && !visible.load(), "private writes leaked");
      check(topology.matches(before.pages(PageFile::topology, {0}).at(0), 1), "unpublished topology leaked");
      check(versions.publish_point(0, {{PageFile::topology, 0, graph_ref, 1}, {PageFile::pq, 0, pq_ref, 1}},
                                   navigation(1, 2, positions), 2,
                                   [&]() noexcept { visible.store(true, std::memory_order_release); }),
            "point publication failed");
      check(!versions.publish(std::move(stale)), "a stale batch rewrote a committed point");
      const auto after = versions.pin();
      check(after.navigation().entries.at(0) == 1, "new query used old entries");
      check(topology.matches(after, PageFile::topology, 0, 2, true) && pq.matches(after, PageFile::pq, 0, 12, true),
            "committed staged pages are invisible to queries");
      const auto outstanding = graph_ref->staged();
      topology.flush(graph_ref);
      pq.flush(pq_ref);
      check(!graph_ref->staged() && outstanding && outstanding->bytes.get()[0] == 2,
            "flush invalidated an outstanding read buffer");
    } catch (...) {
      writer_error = std::current_exception();
    }
    committed.set_value();
    reader.join();
    if (writer_error)
      std::rethrow_exception(writer_error);
    if (reader_error)
      std::rethrow_exception(reader_error);
  }

  void merge_and_repack(const std::filesystem::path &directory) {
    TestPages topology(directory), coords(directory), pq(directory, 4096);
    auto original = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{0, 1});
    auto reordered = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{1, 0});
    PageVersions versions({topology.write(1)}, {coords.write(31)}, {pq.write(11)}, navigation(0, 1, original), 2);
    {
      auto long_query = versions.pin();
      {
        auto abandoned = versions.draft();
        abandoned.replace(PageFile::topology, 0, topology.write(9));
        abandoned.replace(PageFile::pq, 0, pq.write(19));
      }
      check(versions.pin().generation() == 0, "aborted batch changed published generation");
      check(topology.slots.counts().reusable == 1 && pq.slots.counts().reusable == 1,
            "aborted batch did not release private locations");
      {
        // Repack growing PQ page map from 1 page to 2 pages.
        auto batch = versions.draft();
        batch.replace(PageFile::topology, 0, topology.write(2));
        batch.resize(PageFile::pq, 2);
        batch.replace(PageFile::pq, 0, pq.write(12));
        batch.replace(PageFile::pq, 1, pq.write(13));
        batch.set_navigation(navigation(1, 2, reordered));
        check(versions.publish(std::move(batch)), "first batch publication failed");
      }
      auto middle = versions.pin();
      check(middle.page_count(PageFile::pq) == 2, "PQ page map did not grow on repack");
      {
        // Second batch shrinking PQ page map back to 1 page.
        auto batch = versions.draft();
        batch.replace(PageFile::topology, 0, topology.write(3));
        batch.resize(PageFile::pq, 1);
        batch.replace(PageFile::pq, 0, pq.write(14));
        batch.set_navigation(navigation(0, 3, reordered));
        check(versions.publish(std::move(batch)), "second batch publication failed");
      }
      const auto current = versions.pin();
      check(long_query.generation() == 0 && middle.generation() == 1 && current.generation() == 2,
            "query generation changed");
      check(long_query.navigation().center_x.at(0) == 1 && *long_query.navigation().pq_positions == *original &&
                topology.matches(long_query.pages(PageFile::topology, {0}).at(0), 1) &&
                pq.matches(long_query.pages(PageFile::pq, {0}).at(0), 11),
            "old query mixed old navigation and new pages");
      check(middle.navigation().center_x.at(0) == 2 && middle.navigation().entries.at(0) == 1 &&
                *middle.navigation().pq_positions == *reordered &&
                topology.matches(middle.pages(PageFile::topology, {0}).at(0), 2) &&
                pq.matches(middle.pages(PageFile::pq, {0}).at(0), 12) &&
                pq.matches(middle.pages(PageFile::pq, {1}).at(0), 13),
            "middle query mixed batch generations");
      check(current.navigation().center_x.at(0) == 3 && current.page_count(PageFile::pq) == 1 &&
                topology.matches(current.pages(PageFile::topology, {0}).at(0), 3) &&
                pq.matches(current.pages(PageFile::pq, {0}).at(0), 14),
            "current query did not read the second published version");
      const auto held = topology.slots.counts();
      check(held.extent == 3 && held.live == 3 && held.reusable == 0,
            "topology positions recycled while old views were active");
      check(pq.slots.counts().live == 4 && pq.slots.counts().reusable == 0,
            "PQ positions recycled while old views were active");
    }
    const auto released = topology.slots.counts();
    check(released.extent == 3 && released.live == 1 && released.reusable == 2,
          "final old query did not release topology positions");
    check(pq.slots.counts().live == 1 && pq.slots.counts().reusable == 3,
          "final old query did not release its PQ positions");
    auto reuse = topology.write(4);
    check(reuse->position() < 2 && topology.slots.counts().extent == 3,
          "allocator grew despite a reusable physical location");
    check(topology.matches(versions.pin().pages(PageFile::topology, {0}).at(0), 3),
          "recycling overwrote a published topology page");
  }

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: check_page_versions TEMP_DIRECTORY\n";
    return 2;
  }
  try {
    LockWaitStats stats;
    LockStatsScope scope(&stats);
    point_commit(argv[1]);
    merge_and_repack(argv[1]);
    std::cout << "point publication, coord visibility, version validation, PQ resize, two merged versions, slot reclamation: PASS\n";
    std::cout << "telemetry: epoch_read_calls=" << stats.epoch_read_calls
              << " epoch_write_calls=" << stats.epoch_write_calls
              << " slot_publish_calls=" << stats.slot_publish_calls << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
