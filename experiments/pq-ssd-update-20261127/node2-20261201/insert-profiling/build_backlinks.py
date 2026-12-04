"""Add observer hooks to an isolated copy of the frozen DRAM profile driver."""
from pathlib import Path
import shutil

import build


def instrument(source):
    original_instrument(source)
    impl = source / "implementation"
    index, store, driver = impl / "dual_update.cpp", impl / "update_store.cpp", source / "dram_driver.cpp"
    shutil.copyfile(build.HERE / "backlink_trace.h", impl / "backlink_trace.h")
    for path in (index, store, driver):
        path.write_text('#include "backlink_trace.h"\n' + path.read_text())

    def before(path, anchor, hook):
        build.replace(path, anchor, hook + anchor)

    before(store, "      insert_io_trace::read(f, page);\n      if (dram)", "      backlink_trace::reading(f, page);\n")
    before(index, "              while (committed_.test(target) && !accounted_.test(target))",
           "              backlink_trace::Row backlink_observer;\n")
    before(index, "                backlink.ranges = { 0, 100, 0, 0 };",
           "                backlink_trace::outcome = backlink_trace::append;\n"
           "                if (insert_io_trace::active)\n"
           "                  ++backlink_trace::lane().marks;\n")
    prune_branch = "              if (original_reverse || native_reverse || options_.acar_angle || n == options_.degree) {"
    build.replace(index, prune_branch, prune_branch + "\n"
                  "                backlink_trace::outcome = n == options_.degree ? backlink_trace::full_prune\n"
                  "                                                               : backlink_trace::partial_prune;\n"
                  "                backlink_trace::target = target;")
    before(index, "                replace_neighbors(page, target, final, undo);\n                if (stale_masks_)",
           "                if (insert_io_trace::active && backlink_trace::outcome == backlink_trace::full_prune &&\n"
           "                    std::find(protected_row.ids.begin(), protected_row.ids.end(), id) != protected_row.ids.end())\n"
           "                  ++backlink_trace::lane().kept_by_full_prune;\n")
    before(driver, '        insert_io_trace::finish("insert", batch);',
           "        backlink_trace::finish(batch);\n")
    build.replace(driver, "                 uint64_t *interval_width = nullptr) {",
                  "                 uint64_t *interval_width = nullptr, unsigned degree_cap = 0,\n"
                  "                 uint64_t *full_degree = nullptr) {")
    before(driver, '      ensure(!index.consolidated(id) || row.empty(), "consolidated node has outgoing edges");',
           "      if (full_degree && !index.deleted(id) && row.size() == degree_cap)\n"
           "        ++*full_degree;\n")
    build.replace(driver, "zero = 0, interval_width = 0;\n        audit(index, false, &unreachable, nullptr, nullptr, &stale, &edges, incoming, &live, &zero, &interval_width);",
                  "zero = 0, interval_width = 0, full_degree = 0;\n"
                  "        audit(index, false, &unreachable, nullptr, nullptr, &stale, &edges, incoming, &live, &zero,\n"
                  "              &interval_width, options.degree, &full_degree);")
    before(driver, '               << ",\\"incoming_checked\\":" << (incoming ? "true" : "false")',
           '               << ",\\"full_degree_live\\":" << full_degree << ",\\"degree_cap\\":" << options.degree\n')


original_instrument = build.instrument

if __name__ == "__main__":
    import sys

    build.instrument = instrument
    campaign, output = map(Path, sys.argv[1:])
    build.build(campaign, output, "profile")
