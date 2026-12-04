"""Build stage-specific copies of the frozen executor."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def replace(path, anchor, changed):
    text = path.read_text()
    if text.count(anchor) != 1:
        raise RuntimeError(f"source anchor changed in {path.name}: {anchor}")
    path.write_text(text.replace(anchor, changed))


def instrument(source):
    impl = source / "implementation"
    index = impl / "dual_update.cpp"
    store = impl / "update_store.cpp"
    driver = source / "dram_driver.cpp"
    shutil.copyfile(HERE / "insert_io_trace.h", impl / "insert_io_trace.h")
    for path in (index, store, driver):
        path.write_text('#include "insert_io_trace.h"\n' + path.read_text())

    def add(path, anchor, text):
        replace(path, anchor, text + anchor)

    add(store, "      if (dram)\n        std::memcpy(buffer.data(), image[f].get()",
        "      insert_io_trace::read(f, page);\n")
    add(store, "      require(!read_only_coordinates || f != static_cast<unsigned>(File::coordinates),\n"
        '              "cannot write a read-only coordinate image");\n      if (batching)',
        "      insert_io_trace::edit(f, page);\n")
    add(store, "    for (size_t position = 0; position < source_slots.size(); ++position) {",
        """    if (insert_io_trace::active) {
      std::vector<bool> source_pages(extent / impl_->lengths[f]);
      for (const auto slot : source_slots) {
        const size_t page = size_t(slot) * bytes_per_code / impl_->lengths[f];
        if (page >= source_pages.size())
          throw std::runtime_error("invalid logical PQ source page");
        if (!source_pages[page]) {
          source_pages[page] = true;
          insert_io_trace::read(f, page);
        }
      }
    }
""")
    replace(index, "  uint32_t DualUpdate::insert_one(const float *x, const float *y, uint64_t tag, IOStats &stats) {",
            "  uint32_t DualUpdate::insert_one(const float *x, const float *y, uint64_t tag, IOStats &stats) {\n"
            "    insert_io_trace::Scope io_stage(insert_io_trace::other);")
    add(index, "    const size_t candidate_limit = original ? original->size() : options_.C_ins;",
        "    io_stage.set(insert_io_trace::search);\n")
    add(index, "    auto selected = select(id, ids, true, context, {}, diagnosis ? diagnosis->new_edge_trace : nullptr);",
        "    io_stage.set(insert_io_trace::prune);\n")
    anchor = "    auto selected = select(id, ids, true, context, {}, diagnosis ? diagnosis->new_edge_trace : nullptr);"
    replace(index, anchor, anchor + "\n    io_stage.set(insert_io_trace::other);")
    add(index, "    std::vector<std::pair<uint64_t, std::vector<uint32_t>>> groups;\n"
        "    if (original_reverse || native_reverse)", "    io_stage.set(insert_io_trace::backlink);\n")
    add(index, "    require(!protecting || ledger_.count(id) > 0,", "    io_stage.set(insert_io_trace::other);\n")
    replace(driver, "        index.repack_dram_pq();",
            """        insert_io_trace::begin(insert_io_trace::repack);
        index.repack_dram_pq();
        insert_io_trace::finish("repack", batch, (uint64_t(index.allocated()) + 31) / 32);""")
    replace(driver, "        index.refresh_intervals(work, options.update_threads, static_cast<unsigned>(threshold));",
            """        insert_io_trace::begin(insert_io_trace::refresh);
        index.refresh_intervals(work, options.update_threads, static_cast<unsigned>(threshold));
        insert_io_trace::finish("refresh", batch);""")
    replace(driver, "        index.insert_batch(\n",
            "        insert_io_trace::begin();\n        index.insert_batch(\n")
    replace(driver, "                                                        : 0);\n      } else {\n        count = deleted->n;",
            "                                                        : 0);\n"
            '        insert_io_trace::finish("insert", batch);\n      } else {\n        count = deleted->n;')


def build(campaign, output, mode):
    output.mkdir(parents=True, exist_ok=True)
    original = shlex.split((campaign / "gate/compile.command").read_text())
    frozen = next(Path(arg).parent for arg in original if arg.endswith("/dram_driver.cpp"))
    source = output / "src"
    shutil.copytree(frozen, source)
    if mode == "profile":
        instrument(source)
    else:
        path = source / "implementation/dual_update.cpp"
        replace(path, "options.L_ins && options.C_ins && options.C_ins <= options.L_ins &&",
                "options.L_ins && options.C_ins &&")
    target = output / "driver"
    args = [arg.replace(str(frozen), str(source)) if arg != str(campaign / "diagnostic-driver") else str(target)
            for arg in original[3:]]
    if args[0] != "g++":
        raise RuntimeError("unexpected original compiler command")
    with (output / "compile.log").open("w") as log:
        print(shlex.join(args), file=log, flush=True)
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("campaign", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("mode", choices=("profile", "sweep"))
    a = p.parse_args()
    build(a.campaign, a.output, a.mode)
