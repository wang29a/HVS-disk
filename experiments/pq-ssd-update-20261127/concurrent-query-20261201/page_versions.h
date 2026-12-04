#pragma once

#include "concurrent_telemetry.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hvs_update::concurrent {

  // One allocator per backing file. A physical slot can only be written while
  // it is private to a writer. A view keeps its slots alive through I/O completion.
  class PageSlots {
    struct Pool;

   public:
    // Buffers are immutable once a slot has been acquired.
    struct StagedPage {
      std::shared_ptr<const unsigned char> bytes;
      size_t size;
    };
    using Buffer = std::shared_ptr<const StagedPage>;

    // Allocate an O_DIRECT-aligned immutable copy of [src, src + bytes).
    static Buffer make_staged_buffer(const unsigned char *src, size_t bytes, size_t alignment = 8192);

    class Slot {
     public:
      ~Slot();
      Slot(const Slot &) = delete;
      Slot &operator=(const Slot &) = delete;
      bool has_position() const noexcept;
      uint64_t position() const;
      Buffer staged() const;
      // Used only after the exact staged payload has been written to disk.
      // Existing readers may finish copying their pinned payload afterwards.
      void mark_written(const Buffer &written) const;

     private:
      friend class PageSlots;
      Slot(std::shared_ptr<Pool> pool, Buffer staged);
      std::shared_ptr<Pool> pool_;
      mutable Buffer staged_;
      mutable std::atomic<bool> has_staged_{false};
      uint64_t position_;
    };

    using Ref = std::shared_ptr<const Slot>;

    struct Counts {
      uint64_t extent;
      uint64_t live;
      uint64_t reusable;
    };

    PageSlots();
    PageSlots(const PageSlots &) = delete;
    PageSlots &operator=(const PageSlots &) = delete;
    // Allocate a physical slot (reusing a freed slot if available, else growing extent).
    Ref acquire(Buffer staged = {});
    // Create an in-memory staged-only slot without allocating a physical disk position.
    static Ref acquire_staged_only(Buffer staged);
    Counts counts() const;

   private:
    std::shared_ptr<Pool> pool_;
  };

  enum class PageFile : uint8_t { topology = 0, coordinates = 1, pq = 2 };
  constexpr size_t kPageFileCount = 3;
  using PageMap = std::vector<PageSlots::Ref>;

  struct Navigation {
    std::vector<uint32_t> entries;
    std::vector<float> center_x, center_y;
    std::shared_ptr<const std::vector<uint32_t>> pq_positions;
  };

  struct PageChange {
    PageFile file;
    uint64_t logical;
    PageSlots::Ref slot;
    // If non-zero, requires version > current logical page version.
    uint64_t version = 0;
  };

  class PageVersions {
    struct RetireQueue;
    struct Epoch {
      Epoch(uint64_t id, std::array<PageMap, kPageFileCount> pages,
            std::array<std::vector<uint64_t>, kPageFileCount> page_versions,
            std::shared_ptr<const Navigation> navigation, uint32_t extent,
            std::shared_ptr<RetireQueue> retire_queue);
      ~Epoch();
      const uint64_t id;
      uint64_t revision = 0;
      mutable std::shared_mutex mutex;
      std::array<PageMap, kPageFileCount> pages;
      std::array<std::vector<uint64_t>, kPageFileCount> page_versions;
      std::shared_ptr<const Navigation> navigation;
      uint32_t extent;
      std::shared_ptr<RetireQueue> retire_queue;
    };

   public:
    // Holds the retired Epoch alive after publish_with_lease() until the caller
    // finishes post-publish metadata cleanup and calls arm_retire(callback).
    // Callbacks execute in strict generation FIFO order only after this Epoch
    // and every earlier Epoch have zero remaining QueryView holders.
    class EpochLease {
     public:
      EpochLease() = default;
      EpochLease(EpochLease &&) noexcept = default;
      EpochLease &operator=(EpochLease &&) noexcept = default;
      EpochLease(const EpochLease &) = delete;
      EpochLease &operator=(const EpochLease &) = delete;
      ~EpochLease();
      explicit operator bool() const noexcept {
        return epoch_ != nullptr;
      }
      bool valid() const noexcept {
        return epoch_ != nullptr;
      }
      uint64_t retired_generation() const noexcept {
        return epoch_ ? epoch_->id : 0;
      }
      // Attach a callback to run once this retired Epoch (and all older Epochs)
      // have no active QueryView holders, then release this lease.
      void arm_retire(std::function<void()> callback);

     private:
      friend class PageVersions;
      EpochLease(std::shared_ptr<const Epoch> epoch, std::shared_ptr<RetireQueue> queue);
      std::shared_ptr<const Epoch> epoch_;
      std::shared_ptr<RetireQueue> queue_;
    };
    class QueryView {
     public:
      uint64_t generation() const noexcept {
        return epoch_->id;
      }
      const Navigation &navigation() const noexcept {
        return *navigation_;
      }
      uint32_t visible_extent() const;
      size_t page_count(PageFile file) const;
      std::vector<PageSlots::Ref> pages(PageFile file, const std::vector<uint64_t> &logical) const;
      void pages_into(PageFile file, const std::vector<uint64_t> &logical, std::vector<PageSlots::Ref> &out) const;

     private:
      friend class PageVersions;
      explicit QueryView(std::shared_ptr<const Epoch> epoch, std::shared_ptr<const Navigation> navigation);
      std::shared_ptr<const Epoch> epoch_;
      std::shared_ptr<const Navigation> navigation_;
    };

    class Draft {
     public:
      Draft(Draft &&) = default;
      Draft &operator=(Draft &&) = default;
      uint64_t base_generation() const noexcept {
        return base_ ? base_->id : 0;
      }
      size_t page_count(PageFile file) const;
      // Resize a file's logical page map (e.g., when PQ repack changes page count).
      void resize(PageFile file, size_t new_page_count);
      // Set the new location after its bytes have been written successfully.
      // Automatically extends the map if logical >= current size.
      void replace(PageFile file, uint64_t logical, PageSlots::Ref slot);
      void set_navigation(std::shared_ptr<const Navigation> navigation);
      void set_extent(uint32_t extent);

     private:
      friend class PageVersions;
      Draft(std::shared_ptr<const Epoch> base, uint64_t revision, std::shared_ptr<Epoch> next);
      std::shared_ptr<const Epoch> base_;
      uint64_t revision_;
      std::shared_ptr<Epoch> next_;
    };

    PageVersions(PageMap topology, PageMap coordinates, PageMap pq, std::shared_ptr<const Navigation> navigation,
                 uint32_t extent);

    QueryView pin() const;
    uint64_t current_generation() const;
    size_t current_page_count(PageFile file) const;
    PageSlots::Ref current_slot(PageFile file, uint64_t logical) const;
    void current_slots(PageFile file, const std::vector<uint64_t> &logical, std::vector<PageSlots::Ref> &out) const;

    Draft draft() const;
    // Atomically publishes draft if no point/page publication or batch publication
    // occurred since draft() was created. False leaves current epoch and draft unchanged.
    bool publish(Draft &&draft);
    // Same as publish(), returning an EpochLease pinning the retired Epoch until the caller
    // finishes post-publish cleanup and calls arm_retire(callback). Invalid lease on conflict.
    EpochLease publish_with_lease(Draft &&draft);

    // Publish a single logical page update with monotonic version validation.
    // Must be called under the caller's logical page write lock or with a unique
    // monotonically increasing page version. Returns false if generation or version is stale.
    bool publish_page(uint64_t generation, PageFile file, uint64_t logical, uint64_t new_version,
                      PageSlots::Ref slot);

    // Replace a staged-only slot with its flushed disk-backed physical slot at
    // the exact logical page version. Returns false if generation or version changed.
    bool replace_flushed(uint64_t generation, PageFile file, uint64_t logical, uint64_t expected_version,
                         PageSlots::Ref flushed_slot);

    // The data pages are completed before entry. The callback publishes the
    // committed ID under the same lock as the page map. It may only update
    // in-memory commit state and must not attempt I/O or acquire a page lock.
    template<typename Commit>
    bool publish_point(uint64_t generation, std::vector<PageChange> changes,
                       std::shared_ptr<const Navigation> navigation, uint32_t extent, Commit &&commit) {
      static_assert(std::is_nothrow_invocable_v<Commit>);
      validate_point(changes, navigation);
      auto *stats = tls_lock_stats();
      const uint64_t root_t0 = stats ? steady_now_ns() : 0;
      std::lock_guard<std::mutex> root(root_mutex_);
      if (stats) {
        stats->slot_publish_wait_ns += steady_now_ns() - root_t0;
        ++stats->slot_publish_calls;
      }
      if (current_->id != generation) {
        if (stats)
          ++stats->page_version_rejects;
        return false;
      }
      const uint64_t epoch_t0 = stats ? steady_now_ns() : 0;
      std::unique_lock<std::shared_mutex> lock(current_->mutex);
      if (stats) {
        stats->epoch_write_wait_ns += steady_now_ns() - epoch_t0;
        ++stats->epoch_write_calls;
      }
      if (current_->navigation->pq_positions != navigation->pq_positions)
        throw std::invalid_argument("PQ positions can change only at batch publication");
      // Reject stale page versions before modifying anything.
      for (const auto &change : changes) {
        if (change.version != 0) {
          const auto &vers = current_->page_versions[static_cast<size_t>(change.file)];
          if (change.logical < vers.size() && change.version <= vers[change.logical]) {
            if (stats)
              ++stats->page_version_rejects;
            return false;
          }
        }
      }
      // All potentially throwing preparations precede any change to a slot.
      prepare_point(*current_, changes);
      for (auto &change : changes) {
        const size_t fi = static_cast<size_t>(change.file);
        current_->pages[fi][change.logical].swap(change.slot);
        if (change.version != 0)
          current_->page_versions[fi][change.logical] = change.version;
        else
          ++current_->page_versions[fi][change.logical];
      }
      current_->navigation.swap(navigation);
      if (current_->extent < extent)
        current_->extent = extent;
      std::forward<Commit>(commit)();
      ++current_->revision;
      return true;
    }

   private:
    static void validate_point(std::vector<PageChange> &changes, const std::shared_ptr<const Navigation> &navigation);
    static void prepare_point(Epoch &epoch, const std::vector<PageChange> &changes);
    mutable std::mutex root_mutex_;
    std::shared_ptr<RetireQueue> retire_queue_;
    std::shared_ptr<Epoch> current_;
  };

}  // namespace hvs_update::concurrent
