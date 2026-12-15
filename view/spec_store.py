# Rendering-framework-agnostic spectrogram data layer: memory-maps the
# iq2spectrogram .bin output and serves decimated viewports bounded to a
# target pixel/cell budget, plus the overview max-hold cache for zoomed-out
# views. Extracted from view_spec_interactive.py so the matplotlib viewer
# and the VisPy/Qt viewer (view_spec_vispy.py) share one implementation
# instead of carrying two copies of the decimation logic.
import json
import math
import time
from pathlib import Path

import numpy as np

FILTERS = ['none', 'freq_median', 'time_median', 'zscore_freq']
FREQ_REDUCERS = ['sample', 'mean', 'peak']
DEFAULT_OVERVIEW_TIME = 1024
DEFAULT_OVERVIEW_FREQ = 8
DEFAULT_FREQ_REDUCE = 'sample'


class SpectrogramStore:
    def __init__(self, meta_path, overview_time=DEFAULT_OVERVIEW_TIME,
                 overview_freq=DEFAULT_OVERVIEW_FREQ, build_overview=False,
                 overview_reduce=DEFAULT_FREQ_REDUCE):
        self.meta_path = Path(meta_path)
        with open(self.meta_path) as fh:
            self.meta = json.load(fh)
        self.bin_path = Path(self.meta['bin'])
        self.nfft = int(self.meta['nfft'])
        self.hop = int(self.meta['hop'])
        self.fs = float(self.meta['fs'])
        self.fc = float(self.meta['fc'])

        raw = np.memmap(self.bin_path, dtype=np.float32, mode='r')
        self.nframes = int(raw.size // self.nfft)
        if self.nframes <= 0:
            raise ValueError(f'{self.bin_path} does not contain a complete spectrogram frame')
        self.spec = raw[:self.nframes * self.nfft].reshape(self.nframes, self.nfft)

        self.duration_s = (self.nframes - 1) * self.hop / self.fs
        self.freq_min_mhz = (self.fc - self.fs / 2) / 1e6
        self.freq_max_mhz = (self.fc + (self.nfft / 2 - 1) * self.fs / self.nfft) / 1e6
        self.overview_time = overview_time
        self.overview_freq = overview_freq
        self.overview_reduce = overview_reduce
        self.overview_path = self.meta_path.with_name(
            f'{self.meta_path.stem}_overview_t{overview_time}_f{overview_freq}_{overview_reduce}.npz')
        self.overview = None
        self.overview_shape = None
        if build_overview or self.overview_path.exists():
            self.load_or_build_overview()

    def load_or_build_overview(self):
        if not self.overview_path.exists():
            self.build_overview()
        cached = np.load(self.overview_path)
        cached_reduce = 'peak'
        if 'freq_reduce' in cached.files:
            cached_reduce = str(cached['freq_reduce'].item())
        if (int(cached['nfft']) != self.nfft or
                int(cached['nframes']) != self.nframes or
                int(cached['time_factor']) != self.overview_time or
                int(cached['freq_factor']) != self.overview_freq or
                cached_reduce != self.overview_reduce):
            print(f'overview cache metadata changed; rebuilding {self.overview_path}')
            self.build_overview()
            cached = np.load(self.overview_path)
        self.overview = cached['overview']
        self.overview_shape = self.overview.shape
        print(f'overview cache: {self.overview_path} {self.overview_shape[0]} x {self.overview_shape[1]}')

    def build_overview(self):
        rows = int(math.ceil(self.nframes / self.overview_time))
        cols = int(math.ceil(self.nfft / self.overview_freq))
        out = np.empty((rows, cols), dtype=np.float32)
        started = time.time()
        print(f'building overview cache {self.overview_path} ({rows} x {cols})')
        for r in range(rows):
            r0 = r * self.overview_time
            r1 = min(self.nframes, r0 + self.overview_time)
            block = self.spec[r0:r1, :]
            padded_cols = cols * self.overview_freq
            if padded_cols != self.nfft:
                block = np.pad(block, ((0, 0), (0, padded_cols - self.nfft)), mode='edge')
            block = block.reshape(block.shape[0], cols, self.overview_freq)
            time_peak = block.max(axis=0)
            if self.overview_reduce == 'mean':
                out[r] = time_peak.mean(axis=1)
            elif self.overview_reduce == 'sample':
                out[r] = time_peak[:, self.overview_freq // 2]
            else:
                out[r] = time_peak.max(axis=1)
            if rows >= 20 and (r + 1) % max(1, rows // 20) == 0:
                pct = 100.0 * (r + 1) / rows
                elapsed = time.time() - started
                print(f'  {pct:5.1f}%  {elapsed:6.1f}s', flush=True)
        np.savez_compressed(
            self.overview_path,
            overview=out,
            nfft=np.array(self.nfft),
            nframes=np.array(self.nframes),
            time_factor=np.array(self.overview_time),
            freq_factor=np.array(self.overview_freq),
            freq_reduce=np.array(self.overview_reduce),
        )
        print(f'wrote {self.overview_path} in {time.time() - started:.1f}s')

    def frame_for_time(self, seconds):
        frame = int(math.floor(seconds * self.fs / self.hop))
        return max(0, min(frame, self.nframes - 1))

    def bin_for_freq_mhz(self, mhz):
        hz = mhz * 1e6
        k = int(math.floor((hz - (self.fc - self.fs / 2)) * self.nfft / self.fs))
        return max(0, min(k, self.nfft - 1))

    def viewport(self, t0, t1, f0_mhz, f1_mhz, max_time_px, max_freq_px,
                 max_source_cells, freq_reduce='sample'):
        if t1 <= t0:
            t1 = t0 + self.hop / self.fs
        if f1_mhz <= f0_mhz:
            f1_mhz = f0_mhz + self.fs / self.nfft / 1e6

        fr0 = self.frame_for_time(t0)
        fr1 = self.frame_for_time(t1) + 1
        k0 = self.bin_for_freq_mhz(f0_mhz)
        k1 = self.bin_for_freq_mhz(f1_mhz) + 1
        fr1 = max(fr0 + 1, min(fr1, self.nframes))
        k1 = max(k0 + 1, min(k1, self.nfft))

        rows = fr1 - fr0
        cols = k1 - k0
        time_factor = max(1, int(math.ceil(rows / max_time_px)))
        freq_factor = max(1, int(math.ceil(cols / max_freq_px)))
        out_rows = int(math.ceil(rows / time_factor))
        out_cols = int(math.ceil(cols / freq_factor))
        source_cells = rows * cols
        mode = 'max-hold'

        if source_cells > max_source_cells:
            if (self.overview is not None and freq_reduce == self.overview_reduce and
                    time_factor >= self.overview_time and freq_factor >= self.overview_freq):
                mode = 'overview'
                out = self.overview_view(fr0, fr1, k0, k1, out_rows, out_cols)
                freq_reduce_used = freq_reduce
            else:
                # Fast fallback: sample the visible rectangle instead of
                # scanning it. Building a matching overview cache replaces
                # this with time max-hold plus the selected frequency reducer.
                mode = 'sampled'
                row_idx = np.linspace(fr0, fr1 - 1, out_rows).astype(np.int64)
                col_idx = np.linspace(k0, k1 - 1, out_cols).astype(np.int64)
                out = np.asarray(self.spec[np.ix_(row_idx, col_idx)], dtype=np.float32)
                freq_reduce_used = 'sample'
        else:
            out = np.empty((out_rows, out_cols), dtype=np.float32)
            freq_reduce_used = freq_reduce
            for r in range(out_rows):
                r0 = fr0 + r * time_factor
                r1 = min(fr1, r0 + time_factor)
                block = self.spec[r0:r1, k0:k1]
                if freq_factor > 1:
                    padded_cols = out_cols * freq_factor
                    if padded_cols != cols:
                        block = np.pad(block, ((0, 0), (0, padded_cols - cols)), mode='edge')
                    block = block.reshape(block.shape[0], out_cols, freq_factor)
                    time_peak = block.max(axis=0)
                    if freq_reduce == 'mean':
                        out[r] = time_peak.mean(axis=1)
                    elif freq_reduce == 'sample':
                        out[r] = time_peak[:, freq_factor // 2]
                    else:
                        out[r] = time_peak.max(axis=1)
                else:
                    out[r] = block.max(axis=0)

        extent = [
            fr0 * self.hop / self.fs,
            (fr1 - 1) * self.hop / self.fs,
            (self.fc - self.fs / 2 + k0 * self.fs / self.nfft) / 1e6,
            (self.fc - self.fs / 2 + (k1 - 1) * self.fs / self.nfft) / 1e6,
        ]
        return out, extent, {
            'frame0': fr0, 'frame1': fr1 - 1,
            'bin0': k0, 'bin1': k1 - 1,
            'time_factor': time_factor, 'freq_factor': freq_factor,
            'mode': mode,
            'freq_reduce': freq_reduce_used,
            'source_cells': source_cells,
        }

    def overview_view(self, fr0, fr1, k0, k1, out_rows, out_cols):
        or0 = fr0 // self.overview_time
        or1 = max(or0 + 1, int(math.ceil(fr1 / self.overview_time)))
        ok0 = k0 // self.overview_freq
        ok1 = max(ok0 + 1, int(math.ceil(k1 / self.overview_freq)))
        coarse = self.overview[or0:or1, ok0:ok1]
        rows, cols = coarse.shape
        row_factor = max(1, int(math.ceil(rows / out_rows)))
        col_factor = max(1, int(math.ceil(cols / out_cols)))
        rr = int(math.ceil(rows / row_factor))
        cc = int(math.ceil(cols / col_factor))
        out = np.empty((rr, cc), dtype=np.float32)
        for r in range(rr):
            r0 = r * row_factor
            r1 = min(rows, r0 + row_factor)
            block = coarse[r0:r1, :]
            if col_factor > 1:
                padded_cols = cc * col_factor
                if padded_cols != cols:
                    block = np.pad(block, ((0, 0), (0, padded_cols - cols)), mode='edge')
                block = block.reshape(block.shape[0], cc, col_factor)
                time_peak = block.max(axis=0)
                if self.overview_reduce == 'mean':
                    out[r] = time_peak.mean(axis=1)
                elif self.overview_reduce == 'sample':
                    out[r] = time_peak[:, col_factor // 2]
                else:
                    out[r] = time_peak.max(axis=1)
            else:
                out[r] = block.max(axis=0)
        return out


def apply_filter(data, mode):
    out = data.astype(np.float32, copy=True)
    if mode == 'freq_median':
        out -= np.median(out, axis=0, keepdims=True).astype(np.float32)
    elif mode == 'time_median':
        out -= np.median(out, axis=1, keepdims=True).astype(np.float32)
    elif mode == 'zscore_freq':
        med = np.median(out, axis=0, keepdims=True).astype(np.float32)
        mad = np.median(np.abs(out - med), axis=0, keepdims=True).astype(np.float32)
        out = (out - med) / (1.4826 * mad + 1e-6)
    return out


def fmt_time(seconds):
    if abs(seconds) < 1e-3:
        return f'{seconds * 1e6:.3f} us'
    if abs(seconds) < 1.0:
        return f'{seconds * 1e3:.3f} ms'
    return f'{seconds:.6f} s'


def fmt_freq(mhz):
    return f'{mhz:.6f} MHz'
