#pragma once

// Specialized WaveNet fast path for the A2 standard (Channels=8) and
// A2 nano (Channels=3) models. Shares the same architecture shape; only
// the channel count differs.
//
// When NAM_ENABLE_A2_FAST is defined at build time, wavenet::create_config
// consults is_a2_shape() on every incoming WaveNet config and, on match,
// instantiates an A2FastModel<Channels> instead of the generic WaveNet.
//
// The baseline here is correct-but-unoptimized (plain column-major loops).
// Follow-up optimizations (unrolled GEMV, tap-major nest, factored
// per-kernel-size helpers) plug into the same class.

#if defined(NAM_ENABLE_A2_FAST)

  #include <array>
  #include <memory>
  #include <vector>

  #include "../model_config.h"
  #include "json.hpp"

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

/// \brief Number of layers in an A2 layer array.
constexpr int kNumLayers = 23;
/// \brief Kernel size of the layer-array head rechannel convolution.
constexpr int kHeadKernelSize = 16;
/// \brief LeakyReLU negative-slope used by every layer.
constexpr float kLeakySlope = 0.01f;

/// \brief Per-layer kernel sizes (fixed pattern shared by A2 standard + nano).
inline constexpr std::array<int, kNumLayers> kKernelSizes = {
  6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};

/// \brief Per-layer dilations (fixed pattern shared by A2 standard + nano).
inline constexpr std::array<int, kNumLayers> kDilations = {
  1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};

/// \brief Strict detector: returns true iff config matches the A2 shape.
/// \param config   The "config" sub-object from a .nam WaveNet entry.
/// \param channels Out-param set to 3 (A2 nano) or 8 (A2 standard) on match.
/// \return true if every architectural knob matches the A2 signature exactly.
bool is_a2_shape(const nlohmann::json& config, int* channels);

/// \brief Build a ModelConfig that instantiates the A2 fast path.
/// \pre is_a2_shape(config, ...) returned true.
std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate);

// --- Partitioned inference (Channels=3 nano) ---------------------------------
// Lets a model's layer stack be split across instances/cores/threads. process()
// is left untouched; these are additive. A handle is one A2FastModel<3>; build N
// from the same weights and run a contiguous layer range on each, passing the
// residual / head-accumulator / cond buffers between them. Caller-owned buffer
// sizes (floats): residual, head = 3 * num_frames; cond, out = num_frames.

/// \brief Create a partition handle (one A2FastModel<3>) and Reset it.
void* partition_create(const std::vector<float>& weights, double sampleRate, int maxBufferSize);
/// \brief Destroy a handle from partition_create.
void partition_destroy(void* handle);
/// \brief Chain head: rechannel the raw input into residual_out + cond_out.
void partition_input(void* handle, const float* in, int num_frames, float* residual_out, float* cond_out);
/// \brief Run layers [begin, end) (end < kNumLayers); accumulate head into head_io,
///        advance residual_io.
void partition_layers(void* handle, int begin, int end, int num_frames, const float* cond, float* residual_io,
                      float* head_io);
/// \brief Chain tail: run layers [begin, kNumLayers) then the head conv into out.
void partition_output(void* handle, int begin, int num_frames, const float* cond, const float* residual_in,
                      const float* head_in, float* out);

/// \brief Single-threaded reference: split the layers at `boundaries` across
///        `segments` handles (segments.size() == boundaries.size()+1) and run them
///        in order. Bit-identical to one model's process(); mirror it across
///        cores/threads for parallel inference.
void process_partitioned(const std::vector<void*>& segments, const std::vector<int>& boundaries, const float* in,
                         float* out, int num_frames);

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

#endif // NAM_ENABLE_A2_FAST
