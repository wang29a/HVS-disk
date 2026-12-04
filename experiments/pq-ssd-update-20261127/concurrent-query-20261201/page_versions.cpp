#include "page_versions.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace hvs_update::concurrent {
  namespace {

    constexpr uint64_t unassigned = std::numeric_limits<uint64_t>::max();

    size_t index(PageFile file) {
      return static_cast<size_t>(file);
    }

  }  // namespace

  struct PageSlots::Pool {
    std::mutex mutex;
    std::vector<uint64_t> free_next;
    uint64_t first_free = unassigned;
    uint64_t live = 0;
  };

  PageSlots::Buffer PageSlots::make_staged_buffer(const unsigned char *src, size_t bytes, size_t alignment) {
    if (!src || !bytes)
      throw std::invalid_argument("empty staged buffer source");
    void *raw = nullptr;
    const size_t aligned_bytes = ((bytes + alignment - 1) / alignment) * alignment;
    if (::posix_memalign(&raw, alignment, aligned_bytes) != 0)
      throw std::bad_alloc();
    std::memcpy(raw, src, bytes);
    if (aligned_bytes > bytes)
      std::memset(static_cast<unsigned char *>(raw) + bytes, 0, aligned_bytes - bytes);
    auto owned = std::shared_ptr<const unsigned char>(static_cast<const unsigned char *>(raw),
                                                      [](const unsigned char *p) { std::free(const_cast<unsigned char *>(p)); });
    return std::make_shared<const StagedPage>(StagedPage{std::move(owned), bytes});
  }

  PageSlots::PageSlots() : pool_(std::make_shared<Pool>()) {
  }

  PageSlots::Slot::Slot(std::shared_ptr<Pool> pool, Buffer staged)
      : pool_(std::move(pool)), staged_(std::move(staged)), has_staged_(staged_ != nullptr), position_(unassigned) {
  }

  PageSlots::Slot::~Slot() {
    if (position_ == unassigned || !pool_)
      return;
    auto *stats = tls_lock_stats();
    const uint64_t t0 = stats ? steady_now_ns() : 0;
    std::lock_guard<std::mutex> lock(pool_->mutex);
    if (stats) {
      stats->slot_publish_wait_ns += steady_now_ns() - t0;
      ++stats->slot_publish_calls;
    }
    pool_->free_next[position_] = pool_->first_free;
    pool_->first_free = position_;
    --pool_->live;
  }

  bool PageSlots::Slot::has_position() const noexcept {
    return position_ != unassigned;
  }

  uint64_t PageSlots::Slot::position() const {
    if (position_ == unassigned)
      throw std::logic_error("staged-only slot has no physical disk position");
    return position_;
  }

  PageSlots::Buffer PageSlots::Slot::staged() const {
    if (!has_staged_.load(std::memory_order_acquire))
      return {};
    return std::atomic_load_explicit(&staged_, std::memory_order_acquire);
  }

  void PageSlots::Slot::mark_written(const Buffer &written) const {
    if (position_ == unassigned)
      throw std::logic_error("cannot mark a staged-only slot as written");
    auto expected = written;
    if (!expected || !std::atomic_compare_exchange_strong_explicit(
                         &staged_, &expected, Buffer{}, std::memory_order_release, std::memory_order_relaxed))
      throw std::logic_error("flushed page is not the current staged payload");
    has_staged_.store(false, std::memory_order_release);
  }

  PageSlots::Ref PageSlots::acquire(Buffer staged) {
    if (staged && (!staged->bytes || !staged->size))
      throw std::invalid_argument("empty staged page");
    auto slot = std::shared_ptr<Slot>(new Slot(pool_, std::move(staged)));
    auto *stats = tls_lock_stats();
    const uint64_t t0 = stats ? steady_now_ns() : 0;
    std::lock_guard<std::mutex> lock(pool_->mutex);
    if (stats) {
      stats->slot_publish_wait_ns += steady_now_ns() - t0;
      ++stats->slot_publish_calls;
    }
    if (pool_->first_free == unassigned) {
      const auto position = pool_->free_next.size();
      pool_->free_next.push_back(unassigned);
      slot->position_ = position;
    } else {
      slot->position_ = pool_->first_free;
      pool_->first_free = pool_->free_next[slot->position_];
    }
    ++pool_->live;
    return slot;
  }

  PageSlots::Ref PageSlots::acquire_staged_only(Buffer staged) {
    if (!staged || !staged->bytes || !staged->size)
      throw std::invalid_argument("staged-only slot requires non-empty staged page");
    return std::shared_ptr<Slot>(new Slot(nullptr, std::move(staged)));
  }

  PageSlots::Counts PageSlots::counts() const {
    std::lock_guard<std::mutex> lock(pool_->mutex);
    return {pool_->free_next.size(), pool_->live, pool_->free_next.size() - pool_->live};
  }

  struct PageVersions::RetireQueue {
    struct Entry {
      uint64_t gen;
      std::weak_ptr<const Epoch> epoch;
      std::function<void()> callback;
    };
    std::mutex mutex;
    std::deque<Entry> entries;

    void enqueue(uint64_t gen, std::weak_ptr<const Epoch> epoch) {
      std::lock_guard<std::mutex> lock(mutex);
      entries.push_back({gen, std::move(epoch), {}});
    }

    void attach_callback(uint64_t gen, std::function<void()> cb) {
      std::lock_guard<std::mutex> lock(mutex);
      for (auto &e : entries) {
        if (e.gen == gen) {
          e.callback = std::move(cb);
          return;
        }
      }
      throw std::logic_error("retire queue missing generation for EpochLease");
    }

    void drain() {
      std::vector<std::function<void()>> ready;
      {
        std::lock_guard<std::mutex> lock(mutex);
        while (!entries.empty() && entries.front().epoch.expired()) {
          if (entries.front().callback)
            ready.push_back(std::move(entries.front().callback));
          entries.pop_front();
        }
      }
      for (auto &cb : ready)
        cb();
    }
  };

  PageVersions::Epoch::Epoch(uint64_t id_, std::array<PageMap, kPageFileCount> pages_,
                             std::array<std::vector<uint64_t>, kPageFileCount> page_versions_,
                             std::shared_ptr<const Navigation> navigation_, uint32_t extent_,
                             std::shared_ptr<RetireQueue> retire_queue_)
      : id(id_), pages(std::move(pages_)), page_versions(std::move(page_versions_)), navigation(std::move(navigation_)),
        extent(extent_), retire_queue(std::move(retire_queue_)) {
  }

  PageVersions::Epoch::~Epoch() {
    if (retire_queue)
      retire_queue->drain();
  }

  PageVersions::EpochLease::EpochLease(std::shared_ptr<const Epoch> epoch, std::shared_ptr<RetireQueue> queue)
      : epoch_(std::move(epoch)), queue_(std::move(queue)) {
  }

  PageVersions::EpochLease::~EpochLease() {
    auto q = std::move(queue_);
    epoch_.reset();
    if (q)
      q->drain();
  }

  void PageVersions::EpochLease::arm_retire(std::function<void()> callback) {
    if (!epoch_ || !queue_)
      throw std::logic_error("cannot arm_retire on an empty EpochLease");
    const uint64_t gen = epoch_->id;
    auto q = std::move(queue_);
    if (callback)
      q->attach_callback(gen, std::move(callback));
    epoch_.reset();
    q->drain();
  }

  PageVersions::QueryView::QueryView(std::shared_ptr<const Epoch> epoch, std::shared_ptr<const Navigation> navigation)
      : epoch_(std::move(epoch)), navigation_(std::move(navigation)) {
  }

  uint32_t PageVersions::QueryView::visible_extent() const {
    auto *stats = tls_lock_stats();
    const uint64_t t0 = stats ? steady_now_ns() : 0;
    std::shared_lock<std::shared_mutex> lock(epoch_->mutex);
    if (stats) {
      stats->epoch_read_wait_ns += steady_now_ns() - t0;
      ++stats->epoch_read_calls;
    }
    return epoch_->extent;
  }

  size_t PageVersions::QueryView::page_count(PageFile file) const {
    auto *stats = tls_lock_stats();
    const uint64_t t0 = stats ? steady_now_ns() : 0;
    std::shared_lock<std::shared_mutex> lock(epoch_->mutex);
    if (stats) {
      stats->epoch_read_wait_ns += steady_now_ns() - t0;
      ++stats->epoch_read_calls;
    }
    return epoch_->pages[index(file)].size();
  }

  void PageVersions::QueryView::pages_into(PageFile file, const std::vector<uint64_t> &logical,
                                           std::vector<PageSlots::Ref> &out) const {
    out.clear();
    out.reserve(logical.size());
    auto *stats = tls_lock_stats();
    const uint64_t t0 = stats ? steady_now_ns() : 0;
    std::shared_lock<std::shared_mutex> lock(epoch_->mutex);
    if (stats) {
      stats->epoch_read_wait_ns += steady_now_ns() - t0;
      ++stats->epoch_read_calls;
    }
    const auto &map = epoch_->pages[index(file)];
    for (auto page : logical) {
      const auto &slot = map.at(page);
      if (!slot)
        throw std::out_of_range("query page has not been published");
      out.push_back(slot);
    }
  }

  std::vector<PageSlots::Ref> PageVersions::QueryView::pages(PageFile file,
                                                             const std::vector<uint64_t> &logical) const {
    std::vector<PageSlots::Ref> result;
    pages_into(file, logical, result);
    return result;
  }

  PageVersions::PageVersions(PageMap topology, PageMap coordinates, PageMap pq,
                             std::shared_ptr<const Navigation> navigation, uint32_t extent) {
    if (!navigation || !navigation->pq_positions)
      throw std::invalid_argument("index generation has no navigation state");
    std::array<PageMap, kPageFileCount> maps{std::move(topology), std::move(coordinates), std::move(pq)};
    std::array<std::vector<uint64_t>, kPageFileCount> versions;
    for (size_t i = 0; i < kPageFileCount; ++i)
      versions[i].assign(maps[i].size(), 0);
    retire_queue_ = std::make_shared<RetireQueue>();
    current_ = std::make_shared<Epoch>(0, std::move(maps), std::move(versions), std::move(navigation), extent,
                                       retire_queue_);
  }

  PageVersions::QueryView PageVersions::pin() const {
    auto *stats = tls_lock_stats();
    const uint64_t root_t0 = stats ? steady_now_ns() : 0;
    std::lock_guard<std::mutex> root(root_mutex_);
    if (stats) {
      stats->slot_publish_wait_ns += steady_now_ns() - root_t0;
      ++stats->slot_publish_calls;
    }
    const uint64_t epoch_t0 = stats ? steady_now_ns() : 0;
    std::shared_lock<std::shared_mutex> lock(current_->mutex);
    if (stats) {
      stats->epoch_read_wait_ns += steady_now_ns() - epoch_t0;
      ++stats->epoch_read_calls;
    }
    return QueryView(current_, current_->navigation);
  }

  uint64_t PageVersions::current_generation() const {
    std::lock_guard<std::mutex> root(root_mutex_);
    return current_->id;
  }

  size_t PageVersions::current_page_count(PageFile file) const {
    std::lock_guard<std::mutex> root(root_mutex_);
    std::shared_lock<std::shared_mutex> lock(current_->mutex);
    return current_->pages[index(file)].size();
  }

  PageSlots::Ref PageVersions::current_slot(PageFile file, uint64_t logical) const {
    std::shared_ptr<Epoch> epoch;
    {
      std::lock_guard<std::mutex> root(root_mutex_);
      epoch = current_;
    }
    std::shared_lock<std::shared_mutex> lock(epoch->mutex);
    const auto &map = epoch->pages[index(file)];
    if (logical >= map.size())
      return {};
    return map[logical];
  }

  void PageVersions::current_slots(PageFile file, const std::vector<uint64_t> &logical,
                                   std::vector<PageSlots::Ref> &out) const {
    out.clear();
    out.reserve(logical.size());
    std::shared_ptr<Epoch> epoch;
    {
      std::lock_guard<std::mutex> root(root_mutex_);
      epoch = current_;
    }
    std::shared_lock<std::shared_mutex> lock(epoch->mutex);
    const auto &map = epoch->pages[index(file)];
    for (uint64_t page : logical) {
      if (page >= map.size())
        out.push_back({});
      else
        out.push_back(map[page]);
    }
  }

  PageVersions::Draft::Draft(std::shared_ptr<const Epoch> base, uint64_t revision, std::shared_ptr<Epoch> next)
      : base_(std::move(base)), revision_(revision), next_(std::move(next)) {
  }

  size_t PageVersions::Draft::page_count(PageFile file) const {
    return next_->pages[index(file)].size();
  }

  void PageVersions::Draft::resize(PageFile file, size_t new_page_count) {
    const size_t fi = index(file);
    next_->pages[fi].resize(new_page_count);
    next_->page_versions[fi].resize(new_page_count, 0);
  }

  void PageVersions::Draft::replace(PageFile file, uint64_t logical, PageSlots::Ref slot) {
    if (!slot || slot->staged() || !slot->has_position())
      throw std::invalid_argument("batch replacement page has not completed its backing write");
    const size_t fi = index(file);
    auto &map = next_->pages[fi];
    auto &vers = next_->page_versions[fi];
    if (logical >= map.size()) {
      map.resize(static_cast<size_t>(logical + 1));
      vers.resize(static_cast<size_t>(logical + 1), 0);
    }
    map[logical] = std::move(slot);
    ++vers[logical];
  }

  void PageVersions::Draft::set_navigation(std::shared_ptr<const Navigation> navigation) {
    if (!navigation || !navigation->pq_positions)
      throw std::invalid_argument("replacement navigation has no PQ positions");
    next_->navigation = std::move(navigation);
  }

  void PageVersions::Draft::set_extent(uint32_t extent) {
    next_->extent = extent;
  }

  PageVersions::Draft PageVersions::draft() const {
    std::shared_ptr<const Epoch> base;
    {
      std::lock_guard<std::mutex> root(root_mutex_);
      base = current_;
    }
    std::shared_lock<std::shared_mutex> lock(base->mutex);
    auto next = std::make_shared<Epoch>(base->id + 1, base->pages, base->page_versions, base->navigation, base->extent,
                                        retire_queue_);
    return Draft(base, base->revision, std::move(next));
  }

  PageVersions::EpochLease PageVersions::publish_with_lease(Draft &&draft) {
    if (!draft.next_)
      throw std::invalid_argument("draft has already been published");
    for (size_t fi = 0; fi < kPageFileCount; ++fi) {
      for (const auto &slot : draft.next_->pages[fi])
        if (!slot)
          throw std::invalid_argument("draft contains an unpublished page hole");
    }
    std::shared_ptr<const Epoch> retired;
    {
      auto *stats = tls_lock_stats();
      const uint64_t root_t0 = stats ? steady_now_ns() : 0;
      std::lock_guard<std::mutex> root(root_mutex_);
      if (stats) {
        stats->slot_publish_wait_ns += steady_now_ns() - root_t0;
        ++stats->slot_publish_calls;
      }
      if (current_ != draft.base_ || current_->revision != draft.revision_) {
        if (stats)
          ++stats->page_version_rejects;
        return EpochLease{};
      }
      retired = current_;
      retire_queue_->enqueue(retired->id, retired);
      current_.swap(draft.next_);
    }
    draft.base_.reset();
    draft.next_.reset();
    return EpochLease(std::move(retired), retire_queue_);
  }

  bool PageVersions::publish(Draft &&draft) {
    auto lease = publish_with_lease(std::move(draft));
    return lease.valid();
  }

  bool PageVersions::publish_page(uint64_t generation, PageFile file, uint64_t logical, uint64_t new_version,
                                  PageSlots::Ref slot) {
    if (!slot || new_version == 0)
      throw std::invalid_argument("publish_page requires non-null slot and positive version");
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
    const size_t fi = index(file);
    auto &map = current_->pages[fi];
    auto &vers = current_->page_versions[fi];
    if (logical < vers.size() && new_version <= vers[logical]) {
      if (stats)
        ++stats->page_version_rejects;
      return false;
    }
    if (logical >= map.size()) {
      const size_t needed = static_cast<size_t>(logical + 1);
      if (needed > map.capacity()) {
        const size_t room = map.max_size() - map.capacity();
        const size_t growth = std::min(map.capacity() / 2, room);
        const size_t target = std::max(needed, map.capacity() + growth);
        map.reserve(target);
        vers.reserve(target);
      }
      map.resize(needed);
      vers.resize(needed, 0);
    }
    map[logical].swap(slot);
    vers[logical] = new_version;
    ++current_->revision;
    return true;
  }

  bool PageVersions::replace_flushed(uint64_t generation, PageFile file, uint64_t logical, uint64_t expected_version,
                                     PageSlots::Ref flushed_slot) {
    if (!flushed_slot || flushed_slot->staged() || !flushed_slot->has_position())
      throw std::invalid_argument("replace_flushed requires a disk-backed slot");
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
    const size_t fi = index(file);
    auto &map = current_->pages[fi];
    auto &vers = current_->page_versions[fi];
    if (logical >= map.size() || vers[logical] != expected_version) {
      if (stats)
        ++stats->page_version_rejects;
      return false;
    }
    map[logical].swap(flushed_slot);
    ++current_->revision;
    return true;
  }

  void PageVersions::validate_point(std::vector<PageChange> &changes,
                                    const std::shared_ptr<const Navigation> &navigation) {
    if (!navigation || !navigation->pq_positions)
      throw std::invalid_argument("point publication has no PQ positions");
    auto key = [](const PageChange &change) { return std::tie(change.file, change.logical); };
    std::sort(changes.begin(), changes.end(), [&](const auto &a, const auto &b) { return key(a) < key(b); });
    for (size_t i = 0; i < changes.size(); ++i) {
      if (!changes[i].slot || (i && key(changes[i - 1]) == key(changes[i])))
        throw std::invalid_argument("invalid or duplicate point page");
    }
  }

  void PageVersions::prepare_point(Epoch &epoch, const std::vector<PageChange> &changes) {
    auto sizes = std::array<size_t, kPageFileCount>{epoch.pages[0].size(), epoch.pages[1].size(), epoch.pages[2].size()};
    for (const auto &change : changes) {
      const size_t fi = index(change.file);
      auto &size = sizes[fi];
      if (change.logical >= epoch.pages[fi].max_size())
        throw std::out_of_range("point page exceeds addressable map");
      size = std::max(size, static_cast<size_t>(change.logical + 1));
    }
    for (size_t i = 0; i < kPageFileCount; ++i) {
      auto &map = epoch.pages[i];
      auto &vers = epoch.page_versions[i];
      if (sizes[i] > map.capacity()) {
        const auto room = map.max_size() - map.capacity();
        const auto growth = std::min(map.capacity() / 2, room);
        const auto target = std::max(sizes[i], map.capacity() + growth);
        map.reserve(target);
        vers.reserve(target);
      }
    }
    for (size_t i = 0; i < kPageFileCount; ++i) {
      epoch.pages[i].resize(sizes[i]);
      epoch.page_versions[i].resize(sizes[i], 0);
    }
  }

}  // namespace hvs_update::concurrent
