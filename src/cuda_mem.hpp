/**
 * @file cuda_mem.hpp
 * @brief Free/total device memory query, shared by the OOM guards in the
 * pedagogical whole-buffer pipelines (dedisp.cpp, dmsearch.cpp,
 * radar_pulses.cpp, stageC_spectrogram.cpp) and the chunk-size
 * auto-sizing in iq2spectrogram.cpp.
 *
 * This repo targets NVIDIA GPUs via the CUDA backend specifically (see
 * README), so going straight to the CUDA runtime for this -- there's no
 * portable SYCL "free memory" query -- is consistent with the rest of the
 * pipeline's direct cuFFT/CUDA interop.
 */
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

/// @namespace cuda_mem
/// @brief Free/total CUDA device memory query.
namespace cuda_mem {

/// Free and total global memory on the current CUDA device, in bytes.
/// @param[out] free_bytes Free device memory, or 0 if the query failed
/// (callers should treat 0 as "unknown" and fall back to a static
/// default/guard rather than treating it as literally zero free memory).
/// @param[out] total_bytes Total device memory, or 0 if the query failed.
inline void query(size_t* free_bytes, size_t* total_bytes) {
  if (cudaMemGetInfo(free_bytes, total_bytes) != cudaSuccess) {
    *free_bytes = 0;
    *total_bytes = 0;
  }
}

} // namespace cuda_mem
