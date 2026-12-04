"""Build an isolated replay driver with the existing variable coordinate page size."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def replace(path, old, new):
    src=path.read_text()
    if src.count(old)!=1:
        raise RuntimeError(f"unexpected source for {path.name}: {old}")
    path.write_text(src.replace(old,new))


def use_coordinate_size_in_stats(driver):
    replace(driver, "unsigned pq_bytes = page_bytes) {\n    const char *files[]",
            "unsigned pq_bytes = page_bytes, unsigned coord_bytes = page_bytes) {\n    const char *files[]")
    replace(driver, '    out << ",\\\"pq_page_bytes\\\":" << pq_bytes;\n',
            '    const unsigned sizes[] = {page_bytes, coord_bytes, pq_bytes};\n'
            '    out << ",\\\"pq_page_bytes\\\":" << pq_bytes << ",\\\"coord_page_bytes\\\":" << coord_bytes;\n')
    replace(driver, "work.write_pages[i] * (i == static_cast<unsigned>(File::pq) ? pq_bytes : page_bytes)",
            "work.write_pages[i] * sizes[i]")
    for work in ("probe", "work", "update"):
        replace(driver, f"stats(report, {work}, options.pq_page_bytes);",
                f"stats(report, {work}, options.pq_page_bytes, options.coord_page_bytes);")


def main(campaign,out):
    frozen=campaign/"analysis/insert-depth-20261202/sweep-build/src"
    source=out/"src"
    shutil.copytree(frozen,source)
    impl=source/"implementation"
    r=lambda f,a,b:replace(impl/f,a,b)
    r("dual_update.h","    unsigned pq_page_bytes = page_bytes;",
      "    unsigned pq_page_bytes = page_bytes;\n    unsigned coord_page_bytes = page_bytes;")
    r("dual_update.cpp","    coord_per_page_ = page_bytes / (uint64_t(d1_ + d2_) * 4);",
      '    require(options_.coord_page_bytes == 4096 || options_.coord_page_bytes == page_bytes, "invalid coordinate page size");\n'
      '    require(options_.coord_page_bytes % (uint64_t(d1_ + d2_) * 4) == 0, "unaligned coordinate record");\n'
      '    coord_per_page_ = options_.coord_page_bytes / (uint64_t(d1_ + d2_) * 4);')
    r("dual_update.cpp","options_.dram, options_.pq_page_bytes, options_.read_only_coordinates);",
      "options_.dram, options_.pq_page_bytes, options_.read_only_coordinates, options_.coord_page_bytes);")
    r("dual_update.cpp","    explicit RepairCoordinates(size_t pages) : offset(pages, missing) {}",
      "    size_t page_len;\n    explicit RepairCoordinates(size_t pages, size_t len) : offset(pages, missing), page_len(len) {}")
    r("dual_update.cpp","const auto bytes = pages.size() * page_bytes;","const auto bytes = pages.size() * page_len;")
    r("dual_update.cpp"," + uint64_t(offset[page]) * page_bytes;"," + uint64_t(offset[page]) * page_len;")
    r("dual_update.cpp","RepairCoordinates resident(physical_pages);","RepairCoordinates resident(physical_pages, options_.coord_page_bytes);")
    r("update_store.h","bool dram, unsigned pq_bytes = page_bytes, bool read_only_coordinates = false);",
      "bool dram, unsigned pq_bytes = page_bytes, bool read_only_coordinates = false, unsigned coord_bytes = page_bytes);")
    r("update_store.cpp","bool use_dram, unsigned pq_bytes, bool read_only_coords)",
      "bool use_dram, unsigned pq_bytes, bool read_only_coords, unsigned coord_bytes)")
    r("update_store.cpp","lengths{page_bytes, page_bytes, pq_bytes}","lengths{page_bytes, coord_bytes, pq_bytes}")
    r("update_store.cpp","bool read_only_coordinates)\n      : impl_(std::make_unique<Impl>(paths, capacity, dram, pq_bytes, read_only_coordinates))",
      "bool read_only_coordinates, unsigned coord_bytes)\n      : impl_(std::make_unique<Impl>(paths, capacity, dram, pq_bytes, read_only_coordinates, coord_bytes))")
    r("update_store.cpp","    constexpr size_t max_run_pages = (2 * 1024 * 1024) / page_bytes;",
      "    const size_t page_len = impl_->lengths[file];\n    const size_t max_run_pages = (2 * 1024 * 1024) / page_len;")
    for line in ("const auto bytes = (end - i) * page_bytes;",
                 "auto *dst = buffer + i * page_bytes;",
                 "const auto offset = pages[i] * page_bytes;"):
        r("update_store.cpp",line,line.replace("page_bytes","page_len"))
    replace(source/"dram_driver.cpp",'      } else if (flag == "--pq-page-kib") {',
            '      } else if (flag == "--coord-page-kib") {\n'
            '        options.coord_page_bytes = 1024 * std::stoul(value);\n'
            '      } else if (flag == "--pq-page-kib") {')
    use_coordinate_size_in_stats(source/"dram_driver.cpp")
    original=shlex.split((campaign/"gate/compile.command").read_text())[3:]
    archived=next(Path(arg).parent for arg in original if arg.endswith("/dram_driver.cpp"))
    original=[x.replace(str(archived),str(source)) if x!=str(campaign/"diagnostic-driver") else str(out/"driver")
              for x in original]
    trainer=[x for x in original if not (x.startswith(str(source)+"/") and x.endswith(".cpp"))]
    trainer.insert(trainer.index(next(x for x in trainer if x.endswith("libpipeann.a"))),
                   str(Path(__file__).with_name("train_pq.cpp")))
    trainer[trainer.index("-o")+1]=str(out/"train-pq")
    with (out/"build.log").open("w") as log:
        for command in (original,trainer):
            print(shlex.join(command),file=log,flush=True)
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
