#include "aux_utils.h"
#include "partition_and_pq.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  void require(bool condition, const char *message) {
    if (!condition)
      throw std::runtime_error(message);
  }

  void sample(const std::string &vectors, const std::string &output) {
    size_t n = 0, dimensions = 0, sampled_n = 0;
    pipeann::get_bin_metadata(vectors, n, dimensions);
    require(n > 0 && dimensions > 0, "invalid base matrix");
    const auto target = std::max<size_t>(1, std::min<size_t>(
        pipeann::MAX_PQ_TRAINING_SET_SIZE, std::lround(pipeann::PQ_TRAINING_SET_FRACTION * n)));
    std::unique_ptr<float[]> sampled;
    auto sample_dim = dimensions;
    gen_random_slice<float>(vectors, double(target) / double(n), sampled, sampled_n, sample_dim);
    require(sample_dim == dimensions && sampled_n >= 256, "invalid sampled matrix");
    std::ofstream stream(output, std::ios::binary);
    const uint32_t header[] = {static_cast<uint32_t>(sampled_n), static_cast<uint32_t>(sample_dim)};
    stream.write(reinterpret_cast<const char *>(header), sizeof(header));
    stream.write(reinterpret_cast<const char *>(sampled.get()), sampled_n * sample_dim * sizeof(float));
    stream.close();
    require(bool(stream), "write frozen training sample");
    std::cout << "Target=" << target << " sampled=" << sampled_n << " dimensions=" << sample_dim << '\n';
  }

  void train(const std::string &sample_file, const std::string &base, unsigned width,
             const std::string &book, const std::string &codes) {
    size_t n = 0, dimensions = 0;
    std::vector<float> samples;
    pipeann::load_bin<float>(sample_file, samples, n, dimensions, 0);
    require(width > 0 && width <= dimensions && n >= 256, "invalid PQ training parameters");
    constexpr unsigned centers = 256;
    constexpr unsigned iterations = 15;  // The dual-space builder's NUM_KMEANS.
    require(generate_pq_pivots(samples.data(), n, dimensions, centers, width, iterations, book) == 0,
            "PQ codebook training failed");
    require(generate_pq_data_from_pivots<float>(base, centers, width, book, codes) == 0, "PQ encoding failed");
  }
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 4 && std::string(argv[1]) == "sample")
      sample(argv[2], argv[3]);
    else if (argc == 7 && std::string(argv[1]) == "train")
      train(argv[2], argv[3], std::stoul(argv[4]), argv[5], argv[6]);
    else
      throw std::runtime_error("usage: train-pq sample base output | train-pq train sample base width pivots codes");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
