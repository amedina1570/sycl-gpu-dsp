/**
 * @file dmsearch.cpp
 * @brief Blind dispersion-measure search: sweep DM, dedisperse, measure
 * pulse SNR, find the best DM.
 *
 * Input: `crab_spectrogram.bin` (float32 dB, nframes x NFFT). Output:
 * `dm_snr.bin` (pairs of float32: DM, SNR) + best profile. See
 * docs/TUTORIAL.md §3.1.
 */
#include "dsp_math.hpp"
#include "sycl_dsp_math.hpp"
#include "crab_example.hpp"
#include "sycl_util.hpp"
#include "cuda_mem.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <string>

int main(int argc, char** argv){
  const char* inpath = (argc>1)? argv[1] : "crab_spectrogram.bin";
  const char* outcurve = (argc>2)? argv[2] : "dm_snr.bin";
  const char* outprof  = (argc>3)? argv[3] : "crab_bestprofile.bin";

  constexpr int NFFT=crab::NFFT, HOP=crab::HOP;
  const double FS=crab::FS, FC=crab::FC, t_frame=HOP/FS;
  const double DM_MIN=crab::DM_MIN, DM_MAX=crab::DM_MAX, DM_STEP=crab::DM_STEP;
  const int nDM=(int)((DM_MAX-DM_MIN)/DM_STEP)+1;

  sycl::queue q = sycl_util::make_inorder_queue();
  printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::ifstream f(inpath,std::ios::binary|std::ios::ate);
  if(!f){fprintf(stderr,"cannot open %s\n",inpath);return 1;}
  std::streamsize bytes=f.tellg(); f.seekg(0);
  size_t nframes=(bytes/sizeof(float))/NFFT;
  printf("nframes=%zu  DM trials=%d\n", nframes, nDM);
  std::vector<float> spec(nframes*NFFT);
  // Read only whole frames: `bytes` may include a trailing partial frame
  // (e.g. a truncated file) that the buffer above deliberately excludes.
  f.read(reinterpret_cast<char*>(spec.data()), nframes*NFFT*sizeof(float));
  if(!f){fprintf(stderr,"short read from %s\n",inpath);return 1;}

  // This pipeline allocates device buffers sized to the whole spectrogram
  // and the whole DM-trial grid at once -- fine for the small Crab dataset
  // it's hardcoded to, but a large input (e.g. iq2spectrogram's output on a
  // real multi-GB recording) or a very fine/wide DM sweep would silently
  // blow past GPU memory. Fail with a clear message instead of a cryptic
  // OOM/segfault. Prefer checking against currently-free CUDA memory
  // (accurate even if the GPU is shared with another process); fall back
  // to a 90%-of-total heuristic if that query isn't available.
  {
    size_t free_bytes = 0, total_bytes = 0;
    cuda_mem::query(&free_bytes, &total_bytes);
    size_t device_bytes_needed = 2 * nframes*(size_t)NFFT*sizeof(float)          // d_spec + d_lin
                                + (size_t)nDM*NFFT*sizeof(int)                   // d_shift_all
                                + (size_t)nDM*nframes*(sizeof(float)+sizeof(int)); // d_prof_all + d_cnt_all
    size_t budget = free_bytes != 0
        ? free_bytes
        : (size_t)(q.get_device().get_info<sycl::info::device::global_mem_size>() * 0.9);
    if (device_bytes_needed > budget) {
      fprintf(stderr,
        "dmsearch: this file/DM-grid needs ~%.1f GB of GPU memory (~%.1f GB available) -- "
        "this pedagogical pipeline batches every DM trial into one unbounded buffer; "
        "narrow the DM range/step or reduce the input size.\n",
        device_bytes_needed / 1e9, budget / 1e9);
      return 1;
    }
  }

  // Pre-convert spectrogram dB -> linear power once, on device.
  float* d_spec = sycl_util::malloc_device_checked<float>(nframes*NFFT, q, "d_spec");
  float* d_lin  = sycl_util::malloc_device_checked<float>(nframes*NFFT, q, "d_lin");
  q.memcpy(d_spec, spec.data(), nframes*NFFT*sizeof(float));
  q.parallel_for(sycl::range<1>{nframes*NFFT}, [=](sycl::id<1> i){
    d_lin[i[0]] = dsp::power_from_db(d_spec[i[0]]);
  }).wait();

  // Precompute every trial's per-channel frame shift on the host (cheap:
  // nDM*NFFT plain arithmetic) and upload once, instead of nDM separate
  // small host->device copies.
  std::vector<int> shift_all((size_t)nDM * NFFT);
  for (int t = 0; t < nDM; ++t) {
    double DM = DM_MIN + t*DM_STEP;
    std::vector<int> shift = dsp::compute_dm_shifts(DM, FC, FS, NFFT, t_frame);
    std::copy(shift.begin(), shift.end(), shift_all.begin() + (size_t)t*NFFT);
  }
  int*   d_shift_all = sycl_util::malloc_device_checked<int>(shift_all.size(), q, "d_shift_all");
  float* d_prof_all  = sycl_util::malloc_device_checked<float>((size_t)nDM*nframes, q, "d_prof_all");
  int*   d_cnt_all   = sycl_util::malloc_device_checked<int>((size_t)nDM*nframes, q, "d_cnt_all");
  q.memcpy(d_shift_all, shift_all.data(), shift_all.size()*sizeof(int));

  // One batched kernel computes every (trial, frame) profile value: a
  // work-group per (trial, frame) pair, each reducing across NFFT channels
  // in parallel (tree reduction in local memory) instead of one thread
  // summing all 8192 channels serially. This replaces the original nDM
  // separate kernel launches -- each with its own host round trip -- with
  // a single launch and a single wait below.
  constexpr size_t REDUCE_GROUP = 256;
  const size_t ngroups = (size_t)nDM * nframes;
  q.submit([&](sycl::handler& h){
    sycl::local_accessor<float, 1> lsum(sycl::range<1>{REDUCE_GROUP}, h);
    sycl::local_accessor<int, 1>   lcnt(sycl::range<1>{REDUCE_GROUP}, h);
    h.parallel_for(
      sycl::nd_range<1>{sycl::range<1>{ngroups*REDUCE_GROUP}, sycl::range<1>{REDUCE_GROUP}},
      [=](sycl::nd_item<1> it){
        size_t group = it.get_group(0);
        size_t trial = group / nframes;
        size_t fr    = group % nframes;
        size_t tid   = it.get_local_id(0);
        const int* shift = d_shift_all + trial*(size_t)NFFT;

        // Sum linear power over valid channels + count valid channels,
        // striding across the work-group so every thread covers NFFT/
        // REDUCE_GROUP channels.
        float acc = 0.0f; int c = 0;
        for (size_t k = tid; k < (size_t)NFFT; k += REDUCE_GROUP) {
          long src = (long)fr + shift[k];
          if (src >= 0 && src < (long)nframes) { acc += d_lin[src*NFFT + k]; c++; }
        }
        lsum[tid] = acc; lcnt[tid] = c;
        it.barrier(sycl::access::fence_space::local_space);
        for (size_t stride = REDUCE_GROUP/2; stride > 0; stride >>= 1) {
          if (tid < stride) { lsum[tid] += lsum[tid+stride]; lcnt[tid] += lcnt[tid+stride]; }
          it.barrier(sycl::access::fence_space::local_space);
        }
        if (tid == 0) { d_prof_all[group] = lsum[0]; d_cnt_all[group] = lcnt[0]; }
      });
  });

  std::vector<float> prof_all((size_t)nDM*nframes);
  std::vector<int>   cnt_all((size_t)nDM*nframes);
  q.memcpy(prof_all.data(), d_prof_all, prof_all.size()*sizeof(float));
  q.memcpy(cnt_all.data(),  d_cnt_all,  cnt_all.size()*sizeof(int));
  q.wait();

  std::vector<float> curve(nDM*2);
  double best_snr=-1; double best_dm=0; std::vector<float> best(nframes);

  for(int t=0;t<nDM;t++){
    double DM=DM_MIN + t*DM_STEP;
    // Record the trial DM up front so skipped trials (too few fully-covered
    // frames) still map to their DM in the output curve instead of (0, 0).
    curve[2*t]=(float)DM; curve[2*t+1]=0.0f;

    const float* prof_raw = prof_all.data() + (size_t)t*nframes;
    const int*   cnt      = cnt_all.data()  + (size_t)t*nframes;

    // Normalize per-frame by valid channel count (mean power per channel).
    std::vector<float> prof(nframes);
    for(size_t i=0;i<nframes;i++) prof[i] = cnt[i]>0 ? prof_raw[i]/cnt[i] : 0.0f;

    // SNR = (peak - median) / std, using only frames with full channel coverage.
    std::vector<float> full;
    for(size_t i=0;i<nframes;i++) if(cnt[i]==NFFT) full.push_back(prof[i]);
    if(full.size()<(size_t)dsp::MIN_SNR_FRAMES) continue;
    dsp::SnrStats stats = dsp::compute_snr(full);

    curve[2*t+1]=stats.snr;
    if(stats.snr>best_snr){ best_snr=stats.snr; best_dm=DM; best=prof; }
  }

  std::ofstream(outcurve,std::ios::binary)
    .write(reinterpret_cast<char*>(curve.data()), curve.size()*sizeof(float));
  std::ofstream(outprof,std::ios::binary)
    .write(reinterpret_cast<char*>(best.data()), best.size()*sizeof(float));

  // Sidecar JSON so view_dmsearch.py can read HOP/FS instead of hardcoding
  // a second copy of crab_example.hpp's values.
  {
    std::string outcurve_s = outcurve;
    auto pos = outcurve_s.rfind(".bin");
    std::string meta_path = (pos != std::string::npos) ? outcurve_s.substr(0, pos) + ".json"
                                                         : outcurve_s + ".json";
    std::ofstream jf(meta_path);
    jf << std::setprecision(17)
       << "{\n"
       << "  \"nfft\": " << NFFT << ",\n"
       << "  \"hop\": "  << HOP  << ",\n"
       << "  \"fs\": "   << FS   << ",\n"
       << "  \"fc\": "   << FC   << "\n"
       << "}\n";
  }

  printf("BEST DM = %.2f pc/cm^3  (SNR = %.1f)\n", best_dm, best_snr);
  printf("wrote %s and %s\n", outcurve, outprof);

  sycl::free(d_spec,q);sycl::free(d_lin,q);sycl::free(d_shift_all,q);
  sycl::free(d_prof_all,q);sycl::free(d_cnt_all,q);
  return 0;
}
