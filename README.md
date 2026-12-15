# sycl-gpu-dsp

A GPU-accelerated backend for exploring real-world RF signals captured
over the air. You point it at an IQ recording — most directly a capture
from a **Signal Hound SM200B** real-time spectrum analyzer, or any other
SigMF-producing instrument — and it runs the DSP (windowed/batched FFTs,
spectrograms, PSD estimation, pulse-train detection, ...) on an NVIDIA GPU
via SYCL (AdaptiveCpp) and cuFFT, streamed in bounded chunks so file size
isn't limited by host/GPU memory (a few MB up to multi-hundred-GB
captures — see "Large files" below). Python front-ends (`view/*.py`) turn
the GPU-computed results into static plots or an interactive viewer; the
GPU side is invoked as a worker process and talks to them only through
files (SigMF in; `.bin`/`.json`/`.png` out), so it isn't tied to any one
front-end.

**RF hardware**: primarily built around IQ files captured by a **Signal
Hound SM200B** (see "Capturing IQ data" below for how to get a recording
into this pipeline). An Ettus/USRP **B205/B206 mini** is a planned
*optional* live-capture source for later — nothing here talks to one yet;
today everything is file-based.

A worked example from an earlier phase of this project — interstellar
dedispersion of a Crab pulsar giant pulse, built on the same general
pipeline — is kept as a **side project** further down; it's not the main
focus going forward, but it's a real demonstration that the core pipeline
is genuinely signal-agnostic.

**New to the project?** [docs/TUTORIAL.md](docs/TUTORIAL.md) walks through
the SYCL/GPU concepts and the DSP theory behind every tool here, in the
same order the repository is organized — start there if you want to
understand *why*, not just *how to run it*.

## Highlights

- A general **IQ file -> spectrogram** pipeline using **cuFFT via SYCL
  interop** (`AdaptiveCpp_enqueue_custom_operation` + `cufftSetStream`),
  streamed in bounded chunks so file size isn't limited by host/GPU memory,
  with the chunk budget auto-sized from free VRAM
- **RF signal characterization**: Welch PSD, noise floor, and
  occupied-bandwidth estimation for continuous signals
- GPU-accelerated **RADAR/pulsed-signal pulse-train detection**
  (width/PRI/PRF/duty cycle)
- An interactive, no-server spectrogram viewer (pan/zoom/measure/filter,
  bounded to the visible viewport regardless of file size)
- A unified GUI launcher (`view/sycl_dsp_gui.py`) that runs any of the
  tools above against a chosen file from one window
- USM memory management, in-order queues, cooperative work-items, local
  memory, and a hand-written radix-2 Cooley-Tukey FFT (validated against a
  naive DFT) — the SYCL fundamentals the pipeline above is built from
- Side project: incoherent dedispersion and a blind **dispersion-measure
  (DM) search**, applied to a pulsar recording (see "Side project" below)

## Capturing IQ data

Everything here consumes [SigMF](https://sigmf.org/) (`ci16_le`/`cf32_le`
`.sigmf-data`/`.sigmf-meta` pairs) — the instrument you captured with
doesn't matter as long as you can get it into that form.

### From a Signal Hound SM200B

- **Spike 4.0.12 or newer**: the I/Q recorder can export directly to SigMF
  — use that, and point `iq2spectrogram`/the other tools straight at the
  resulting `.sigmf-data`/`.sigmf-meta` pair.
- **Older Spike recordings** (an `.xml` metadata + `.iq` binary pair,
  interleaved 16-bit I/Q with a scale factor in the XML): `pip install
  sigmf`, then run `./sm200b_to_sigmf.sh recording.xml recording`, a thin
  wrapper around the official
  [`sigmf_convert` CLI](https://sigmf.readthedocs.io/en/stable/converters.html)
  that produces `recording.sigmf-data`/`recording.sigmf-meta`. This repo
  doesn't carry its own Signal Hound parser — the official converter already
  does this correctly, and going through SigMF keeps every tool here
  working unchanged regardless of which Signal Hound software version
  produced the capture.
- Either path also writes Signal-Hound-specific fields (reference level,
  scale factor, IF bandwidth) into a `spike:` metadata extension namespace.
  Nothing here reads that namespace yet — every tool treats `ci16_le`
  samples as raw ADC codes, which is enough for exploring relative
  spectral shape/timing but not for calibrated absolute power. `tests/
  test_sm200b_sigmf.sh` checks that a Spike-shaped `.sigmf-meta` (`spike:`
  fields and all) ingests cleanly and that the fields this repo does care
  about (`core:sample_rate`/`core:frequency`/`core:datatype`) are read
  correctly despite them.

### From a USRP B205/B206 mini (optional, planned)

Not yet integrated here — today this is a file-in pipeline. The intent is
a live-capture path later (e.g. via UHD/GNU Radio to a SigMF-wrapped raw
capture), but a B205/B206 mini isn't required for anything in this repo
right now; a file from any SigMF-capable source works the same way.

### From a CSV capture

Some test equipment exports I/Q as CSV instead of SigMF: a header row
followed by one `<I>,<Q>` integer pair per line (this is the format the
[NIST TN 2159](https://doi.org/10.6028/NIST.TN.2159) AWS-3 LTE waveform
dataset ships in). `csv2sigmf` converts one into a `.sigmf-data`/
`.sigmf-meta` pair that every other tool here then reads unchanged. It
streams the file in large blocks with a hand-rolled parser (not
`std::getline`/`std::stringstream`) so it stays fast at hundreds of
millions of lines — tens of seconds for a multi-GB file rather than tens of
minutes.

    make csv2sigmf
    ./build/csv2sigmf path/to/IQ.csv --fs 61.44e6 -o recording
    # -> writes recording.sigmf-data and recording.sigmf-meta

    ./build/iq2spectrogram recording.sigmf-data   # auto-reads the .sigmf-meta

`--fs` is required (the CSV has no embedded sample rate); `--fc` defaults
to 0 (pass `--fc HZ` if you know the exact center frequency). `--datatype`
defaults to `ci16_le` (values must fit a signed 16-bit range — pass
`--datatype cf32_le` if not).

## Unified GUI launcher

Once you have a SigMF file, `view/sycl_dsp_gui.py` is a single entry point
for all four RF-exploration tools below, instead of remembering each one's
own CLI invocation: type a path or click **Browse...** to pick a file (a
native file picker via tkinter), then click to run the spectrogram
explorer, IQ snapshot, Welch PSD, or radar pulse-train detection against
it. The GPU-backed tools (spectrogram, radar pulses) are run as a
subprocess — building them via `make` first if needed — with its output
streamed into the status console line by line as it happens (so a large
file's GPU pass shows its own progress instead of the window just sitting
there looking frozen); their output is also cached (by filename) so
clicking the same tool again doesn't re-run the GPU step. The buttons
disable themselves while a GPU pass is running. The NumPy/SciPy-only tools
(IQ snapshot, Welch PSD) run in-process. Each tool still works exactly as
documented below when run directly — this just orchestrates the same
binaries/scripts.

    python3 view/sycl_dsp_gui.py path/to/recording.sigmf-data

## Quick start: IQ file -> spectrogram image

`iq2spectrogram` combines stage A/C (load, window, batched cuFFT) and the
Python viewer into one command: feed it a SigMF `ci16_le`/`cf32_le` IQ file,
get a spectrogram PNG back. Sample rate, center frequency, and datatype are
auto-read from a `.sigmf-meta` sidecar when present.

    make iq2spectrogram        # auto-detects acpp and CUDA

    ./build/iq2spectrogram path/to/recording.sigmf-data
    # -> writes <stem>_spectrogram.{bin,json,png} next to your working directory

Or use the wrapper, which builds it for you (only when the source has
changed) before running it:

    ./run_iq2spectrogram.sh path/to/recording.sigmf-data [options...]

Options: `--nfft`, `--hop`, `--fs`, `--fc`, `--datatype`, `-o/--out PREFIX`,
`--no-plot` (skip PNG rendering), `--viewer PATH`, `--python PATH`,
`--chunk-mb` (see below). Run with `--help` for the full list.

### Large files

`iq2spectrogram` streams the input in bounded chunks rather than loading the
whole file and building one giant batched cuFFT call: it sizes chunks off
`--chunk-mb` (default: auto-sized to an eighth of currently-free GPU memory,
clamped to a 128–2048 MB range, so a GPU with more room — e.g. a desktop
RTX 40-series card vs. a tighter 8GB laptop GPU — automatically gets bigger,
more efficient chunks with no tuning; pass `--chunk-mb` explicitly to
override, raising it for fewer, larger chunks and more throughput if your
GPU has room, lowering it if you're memory-constrained) and appends each
chunk's rows straight to the output `.bin`, so host RAM and GPU VRAM usage
stay flat regardless of file size — a multi-hundred-GB recording processes
the same way a 10 MB one does, just slower. The viewer (`view/view_spec.py`)
memory-maps the `.bin` and max-hold-decimates it down to the figure's pixel
width instead of loading it whole, so plotting a huge spectrogram doesn't
itself blow out RAM.

For interactive inspection, run the no-server matplotlib viewer on the
`.json` sidecar:

    python3 view/view_spec_interactive.py recording_spectrogram.json

It renders one bounded viewport at a time from the memory-mapped `.bin`, so
zooming, panning, display filters, and two-point time/frequency measurements
do not require loading the whole spectrogram into Python. Very large
full-file views open as a fast sampled overview first; zoomed-in regions
automatically switch back to max-hold decimation. Use the matplotlib
toolbar (including box-zoom) or mouse wheel to navigate, or type a value
into the "Jump to time (s)"/"Jump to freq (MHz)" boxes below the side panel
to recenter the view there directly; the side panel (click an item to
select it) chooses frequency reduction, filters, and colormaps, and its
"Reset view" button (or `r`) returns to the full spectrogram. The default
`sample` reducer keeps the view closer to the static PNG by avoiding
frequency max-hold saturation; `mean` smooths across frequency bins, and
`peak` preserves narrow bursts at the cost of a hotter/noisier display.
`[`/`]` and `{`/`}` tune the display percentile range. `c`, `f`, and `g`
also cycle colormaps, filters, and frequency reducers from the keyboard.

For faster large-file overviews, build a small cache once:

    python3 view/view_spec_interactive.py recording_spectrogram.json --build-overview

The cache is saved next to the sidecar as
`<stem>_overview_t1024_f8_sample.npz`; later runs load it automatically.
Use `--overview-reduce peak` when you specifically want a peak-preserving
cache for burst hunting.

`view/view_spec_vispy.py` is the same tool on a GPU-accelerated VisPy/Qt
canvas instead of matplotlib -- same CLI flags, same keyboard shortcuts,
pan/zoom is an OpenGL texture transform instead of a CPU re-raster:

    python3 view/view_spec_vispy.py recording_spectrogram.json

This is what `sycl_dsp_gui.py`'s Spectrogram button opens. It also has a
"Live Stream (SM200B)" button, staged for a future live-capture roadmap
item -- clicking it today just reports that it isn't wired up yet.

### Quick-look: FFT + time domain + I/Q

For sanity-checking a capture without running the full spectrogram
pipeline, `view/view_iq_snapshot.py` reads a short segment straight from a
raw SigMF IQ file and plots three panels: FFT spectrum, time-domain I/Q
traces, and an I/Q (constellation) scatter. Same `.sigmf-meta`
auto-detection as `iq2spectrogram`.

    python3 view/view_iq_snapshot.py path/to/recording.sigmf-data \
      --offset 0 --nsamp 4096
    # -> writes <stem>_snapshot.png

### RF signal characterization: Welch PSD, occupied bandwidth, noise floor

For continuous RF signals (as opposed to the pulsed captures below),
`view/view_iq_snapshot.py`'s single windowed FFT is a noisy spectral
estimate. `view/view_welch.py` instead averages many overlapping
periodograms (`scipy.signal.welch`) over a longer segment for a much
cleaner power spectral density, and reports a numeric summary alongside
the plot: noise floor, peak, and an occupied-bandwidth estimate (the
contiguous region around the peak that stays within `--obw-down-db` of
it, default 10 dB).

    python3 view/view_welch.py path/to/recording.sigmf-data --duration 20e-3
    # -> writes <stem>_welch.png and <stem>_welch.json

If the peak keeps landing on a narrow spur or CW tone (LO leakage, a
calibration signal, ...) instead of a wider signal you actually care about
elsewhere in the band, add `--obw-smooth-khz 100` (or similar) to smooth
the search before peak-finding — but leave it at the default (0, disabled)
when the signal of interest genuinely is narrowband, where smoothing would
dilute its own peak into the noise floor. Validated against the real NIST
TN 2159 LTE capture used to validate `csv2sigmf`/`iq2spectrogram`: with
smoothing disabled the peak correctly lands on an isolated LO-leakage-like
spur off to one side of the band; with `--obw-smooth-khz 200` it correctly
finds the much wider (~10 MHz within a -10 dB threshold), lower-amplitude
PUSCH channel instead.

### RADAR-like pulse trains

`view/view_radar_pulses.py` extracts pulse parameters from a pulsed
capture: it reads a segment (default 5ms, long enough to span several
repetitions — override with `--duration` or `--nsamp`), detects pulses on
the amplitude envelope (threshold at the midpoint between the noise floor
and peak by default, `--threshold-frac` to tune), and reports pulse width,
PRI, PRF, and duty cycle. It reuses `view_iq_snapshot`'s loader and FFT
computation, swapping the raw I/Q time trace for an envelope plot with
detected pulses shaded — a dense multi-pulse I/Q trace isn't readable, the
envelope is what actually shows the pulse train.

    python3 view/view_radar_pulses.py path/to/recording.sigmf-data \
      --duration 5e-3
    # -> writes <stem>_radar.png and <stem>_radar.json (extracted parameters)

For longer segments than comfortably fit in NumPy, `radar_pulses` is a
GPU-accelerated port of the same detection logic (envelope + boxcar
smoothing on SYCL, thresholding/edge-pairing/stats on host), same CLI
surface, same `.sigmf-meta` auto-detection:

    make radar_pulses
    ./build/radar_pulses path/to/recording.sigmf-data --duration 5e-3
    # -> writes <stem>_radar.json and <stem>_radar_envelope.bin

    python3 view/view_radar_pulses.py <stem>_radar.json
    # -> plots from the precomputed result instead of recomputing in NumPy
    #    (re-reads only a small I/Q slice from the original file)

<a name="building"></a>
## Building

Everything builds through a single auto-detecting Makefile, so the same
commands work on any machine with the toolchain below — no paths to edit:

    make                  # build every program into build/
    make iq2spectrogram   # just the spectrogram pipeline
    make host-tests       # tests that need no GPU/acpp
    make print-config     # show the detected acpp / CUDA path
    make clean

The Makefile auto-detects two machine-specific things and lets you override
either of them (they must be consistent with each other — in particular
`CUDA_PATH` has to be the CUDA release your AdaptiveCpp was built against).
Everything compiles through acpp's `generic` (JIT) target, so there's no GPU
arch to pin ahead of time — the same binary JIT-compiles for whatever GPU
is actually present at runtime, so it works unmodified on e.g. a laptop
RTX 2070 and a desktop RTX 40-series card:

| Variable | Detected from | Override example |
|----------|---------------|------------------|
| `ACPP`      | `acpp` on `PATH`, else `$ACPP_HOME/bin` (default `~/adaptivecpp`) | `make ACPP=/opt/acpp/bin/acpp` |
| `CUDA_PATH` | the `nvcc` on `PATH`, else `/usr/local/cuda` | `make CUDA_PATH=/usr/local/cuda-12.6` |

`source env/acpp-env.sh` first if `acpp` isn't already on your `PATH` (it
adds `$ACPP_HOME/bin`; override `ACPP_HOME` for a non-default install).

## Software requirements

- **Linux** (native or WSL2) — the examples below assume Ubuntu 24.04. On
  WSL2, the NVIDIA driver lives on the Windows side; install the CUDA
  *toolkit* (not another driver) inside WSL
- **NVIDIA GPU + driver** — no specific compute capability to target ahead
  of time; the build uses acpp's `generic` JIT target, which compiles for
  whatever device it finds at runtime
- **CUDA Toolkit** (`nvcc`, `cufft`, `cudart`) — developed against 12.6
- **[AdaptiveCpp](https://github.com/AdaptiveCpp/AdaptiveCpp)** built
  against LLVM 18 + CUDA 12.6, providing the `acpp` SYCL compiler
- **Python 3** with `numpy` and `matplotlib` — only needed to render
  spectrogram/dedispersion/DM-search PNGs via `view/*.py` (`scipy` is
  additionally needed for `view/view_welch.py`)
- **`PyQt6` and `vispy`** — only needed for `view/sycl_dsp_gui.py`'s
  launcher window and `view/view_spec_vispy.py`, the GPU-accelerated
  spectrogram viewer it opens (an OpenGL texture + pan/zoom camera,
  instead of matplotlib's CPU-rasterized redraw); `view/view_spec_interactive.py`
  is the plain-matplotlib equivalent and needs neither
- **g++** with C++17 support — only needed to build the host-side unit
  tests (`tests/host/`); GPU tests and all `acpp`-compiled programs don't
  need it

## Programs

| File | Description |
|------|-------------|
| `view/sycl_dsp_gui.py` | Unified launcher: pick a file once, run any tool below against it from one window |

**General-purpose IQ -> spectrogram pipeline** (works on any SigMF capture,
regardless of which instrument produced it):

| File | Description |
|------|-------------|
| `src/csv2sigmf.cpp`     | Converts a vendor CSV I/Q dump into `.sigmf-data`/`.sigmf-meta`, streamed for hundreds-of-millions-of-lines files |
| `src/stageA_load.cpp`   | SigMF `ci16_le` loader + sanity stats |
| `src/stageB_cufft.cpp`  | cuFFT interop skeleton (synthetic data) |
| `src/stageC_spectrogram.cpp` | Fixed-size demo pipeline: IQ -> windowed batched cuFFT -> spectrogram |
| `src/iq2spectrogram.cpp` | **Combined CLI**: any IQ file in -> spectrogram PNG out, streamed in bounded chunks (stages A+C+viewer) |
| `view/view_spec.py`     | Matplotlib spectrogram viewer, memory-maps + downsamples large `.bin` output |
| `view/view_spec_interactive.py` | No-server interactive spectrogram explorer (matplotlib): pan/zoom/measure/filter/jump-to-time-or-freq, bounded to the visible viewport |
| `view/view_spec_vispy.py` | Same explorer, GPU-accelerated (VisPy canvas + PyQt6): pan/zoom is a texture transform, not a CPU re-raster; opened by `sycl_dsp_gui.py`'s Spectrogram button. Has a staged "Live Stream (SM200B)" button -- not implemented yet, a placeholder for future live-capture support |

**RF signal characterization** (works on any SigMF capture):

| File | Description |
|------|-------------|
| `view/view_iq_snapshot.py` | Quick-look plot (FFT spectrum, time-domain I/Q, I/Q scatter) for a short segment of any SigMF IQ file |
| `view/view_welch.py`    | Welch PSD estimate + noise floor/occupied-bandwidth summary for a segment of any SigMF IQ file |
| `src/radar_pulses.cpp`  | GPU-accelerated envelope + boxcar smoothing (SYCL), threshold/edge-detection/stats (host); width/PRI/PRF/duty cycle |
| `view/view_radar_pulses.py` | Matplotlib viewer -- either all-NumPy standalone on a raw IQ file, or plots `radar_pulses`' precomputed `.json`/`.bin` output |

**SYCL fundamentals** (the building blocks the pipeline above is written from):

| File | Description |
|------|-------------|
| `src/01_usm.cpp`        | USM allocations, in-order queue, explicit transfers |
| `src/02_window.cpp`     | Index-driven Hann window, device-side math |
| `src/03_dft.cpp`        | Naive O(N^2) DFT — correctness baseline |
| `src/04_fft.cpp`        | Single-workgroup radix-2 FFT (local memory + barriers) |

**Side project: pulsar dedispersion** (not the main focus — see below),
built on top of the general pipeline's spectrogram output:

| File | Description |
|------|-------------|
| `src/dedisp.cpp`        | Incoherent dedispersion + pulse profile |
| `src/dmsearch.cpp`      | Blind DM search maximizing pulse SNR |
| `view/view_dedisp.py`, `view/view_dmsearch.py` | Matplotlib viewers for the dedispersion/DM-search outputs |

## Side project: Crab pulsar giant pulse (radio astronomy)

`iq2spectrogram` itself is data-agnostic — point it at any SigMF IQ capture
(a Wi-Fi packet, a cellular downlink, an SM200B capture, whatever) and it
produces a spectrogram. This side project instead runs a full
radio-astronomy chain on top of that same pipeline, from an earlier phase
of this project: a 0.2 s, 20 Msps recording of a Crab pulsar giant pulse
from the Dwingeloo Radio Telescope (SigMF, `ci16_le`, centered at 410 MHz).
It's kept here as a demonstration that the core pipeline is genuinely
general-purpose, not because radio astronomy is this repo's main focus —
that's RF signal exploration (see above).

1. Loads the raw complex int16 IQ
2. Frames it (8192-pt FFT, 75% overlap), applies a Hann window, and runs a
   batched cuFFT to build a spectrogram
3. Recovers the dispersion sweep of the giant pulse across the band
4. Dedisperses to collapse the sweep into a single pulse
5. Runs a DM search, independently recovering **DM ~= 56.75 pc/cm^3**
   (literature value for the Crab: 56.7)

Data: Crab giant pulse, Stichting CAMRAS / M. Fine & T. J. Dijkema,
Zenodo DOI [10.5281/zenodo.13143544](https://doi.org/10.5281/zenodo.13143544),
CC BY-SA 4.0. Not included in this repo — download separately.

## Compiling

Build any single program by name — every program compiles through the same
`generic` SYCL target; the Makefile just also links `cufft`/`cudart` for the
programs that call cuFFT and/or the CUDA runtime directly (`stageB_cufft`,
`stageC_spectrogram`, `iq2spectrogram`, `dedisp`, `dmsearch`,
`radar_pulses`):

    make build/01_usm
    make build/stageC_spectrogram

See `make print-config` for the flags it resolved, and the [Building](#building)
section above for overriding the detected acpp / CUDA path.

## API reference

The reusable headers in `src/*.hpp` (dsp_math.hpp, cli_util.hpp,
sigmf_meta.hpp, dft_lib.hpp/fft_lib.hpp/radar_lib.hpp, etc.) carry full
[Doxygen](https://www.doxygen.nl/) comments; the `.cpp` programs built from
them carry a `@file` brief. Generate the browsable HTML reference with:

    make docs
    # -> open build/docs/html/index.html

(Needs `doxygen` and `dot` (Graphviz), both on `PATH` -- the latter renders
each file's include graph; set `HAVE_DOT = NO` in `Doxyfile` to skip it if
you don't want the dependency.) The generated site also includes this
README and [docs/TUTORIAL.md](docs/TUTORIAL.md) as
browsable pages.

## Testing

Shared host-side logic (SigMF metadata parsing, CSV line parsing, CLI
validation, dispersion math, SNR scoring, pulse-train detection/stats) and
GPU kernels (Hann window, radix-2 FFT vs. naive DFT, batched cuFFT interop,
pulse envelope + smoothing) are split into reusable headers in `src/` and
covered by a [doctest](https://github.com/doctest/doctest)-based suite in
`tests/`:

    ./tests/run_tests.sh          # host tests + GPU tests (needs acpp + GPU)
    ./tests/run_tests.sh --host   # host tests only, no acpp/GPU required

Host tests build with plain `g++` and run anywhere. GPU tests build with
`acpp` (`source env/acpp-env.sh` first) and execute real SYCL/cuFFT kernels
on the GPU, matching the compile flags used above.

`tests/test_chunking.sh` is a separate end-to-end smoke test for
`iq2spectrogram`'s chunked/streaming processing (large-file support): it
generates a synthetic IQ file, runs it once with the default `--chunk-mb`
and once forced into many small chunks, and checks that the two runs produce
byte-identical `.bin` output, that the recovered tone lands in the expected
bin, that a handful of frames match an independent numpy computation of the
same windowed FFT (straight from the raw file, bypassing the chunking logic
entirely), and that `view_spec.py` can plot the result. Byte-identical
wide-vs-narrow chunking only proves the two runs agree with *each other*; a
bug that shifts every chunk's read position by the same fixed offset would
affect both equally and slip through undetected by any spectrogram-based
check — magnitude spectra are shift-invariant, so that specific bug class is
instead caught by a plain unit test on the seek arithmetic
(`chunk_start_sample` in `tests/host/test_cli_util.cpp`).

    ./tests/test_chunking.sh      # needs acpp + GPU, ~1-2 min

`tests/test_radar_pulses.sh` is the equivalent end-to-end smoke test for
`radar_pulses`: it synthesizes a rectangular-envelope pulse train (known
PRI/width) as a complex-baseband IQ file, runs `radar_pulses` on it, checks
the reported width/PRI/PRF/duty-cycle against the known ground truth,
cross-checks against the same file run through the all-NumPy
`view_radar_pulses.py` path (two independent implementations should agree),
and confirms `view_radar_pulses.py` can plot the precomputed `.json` result
without error.

    ./tests/test_radar_pulses.sh  # needs acpp + GPU, numpy; ~10 s

`tests/test_csv2sigmf.sh` is the equivalent end-to-end smoke test for
`csv2sigmf`: it writes a synthetic vendor-style CSV (a known tone, as plain
text), converts it, and confirms `iq2spectrogram` recovers the tone from
the converted `.sigmf-data` with no extra steps — i.e. the two tools'
output/input actually line up. It also checks that a malformed row and an
out-of-range value are both rejected with a clear error instead of silently
producing corrupt output.

    ./tests/test_csv2sigmf.sh     # needs acpp + GPU, numpy; ~10 s

`tests/test_sm200b_sigmf.sh` is the equivalent smoke test for Signal Hound
ingestion: since no real SM200B capture is on hand to test against, it
builds a synthetic `.sigmf-meta` shaped like what Spike's native SigMF
export / `sigmf_convert` actually writes (a `spike:` extension namespace
alongside the `core:` fields) and checks that `iq2spectrogram` reads the
`core:` fields correctly and ignores the rest.

    ./tests/test_sm200b_sigmf.sh  # needs acpp + GPU, numpy; ~10 s

## License

MIT (code). The Crab pulsar dataset is CC BY-SA 4.0 and is not redistributed here.
