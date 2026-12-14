#!/usr/bin/env python3
# Centralized launcher for the RF-exploration tools in this repo: pick an
# input file once, then run any of the GPU-backed/analysis tools against it
# without remembering each one's separate CLI invocation. Each tool keeps
# working exactly as it always has when run directly -- this just
# orchestrates the same binaries/scripts and reuses their existing
# compute/draw functions to display results in their own window.
#
# Spectrogram and Radar pulses need a GPU: they run build/iq2spectrogram /
# build/radar_pulses as a subprocess (auto-building them via `make` first
# if needed) and then open the normal interactive/plot window on the
# result. IQ snapshot and Welch PSD are pure NumPy/SciPy and run in-process.
#
# Usage: ./view/sycl_dsp_gui.py [input-file]
import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button

import view_iq_snapshot as vsnap
import view_welch as vwelch
import view_radar_pulses as vradar
import view_spec_interactive as vspec

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / 'build'


def acpp_env():
    """Replicate env/acpp-env.sh's PATH/LD_LIBRARY_PATH additions, plus the
    CUDA lib64 dir `make` already knows how to find -- so subprocess calls
    to `make`/the built binaries work whether or not the caller's shell
    sourced env/acpp-env.sh first."""
    env = dict(os.environ)
    acpp_home = Path(env.get('ACPP_HOME', Path.home() / 'adaptivecpp'))
    # shutil.which (not a manual Path.exists() scan over PATH) because some
    # PATH entries -- e.g. WSL's Windows interop dirs -- can be unreadable
    # to this user and Path.exists() raises PermissionError there instead
    # of just reporting "not found".
    if shutil.which('acpp') is None:
        env['PATH'] = f'{acpp_home / "bin"}{os.pathsep}{env.get("PATH", "")}'
        env['LD_LIBRARY_PATH'] = f'{acpp_home / "lib"}{os.pathsep}{env.get("LD_LIBRARY_PATH", "")}'
    try:
        cuda_path = subprocess.check_output(
            ['make', '-C', str(ROOT), '-s', 'print-cuda-path'], env=env, text=True).strip()
        if cuda_path:
            env['LD_LIBRARY_PATH'] = f'{cuda_path}/lib64{os.pathsep}{env.get("LD_LIBRARY_PATH", "")}'
    except (subprocess.CalledProcessError, OSError):
        pass
    return env


class Launcher:
    def __init__(self, initial_input=None):
        self.env = acpp_env()
        self.tool_figs = []  # keep references so figures aren't garbage-collected

        self.fig = plt.figure(figsize=(9, 7))
        self.fig.canvas.manager.set_window_title('sycl-gpu-dsp -- tool launcher')
        self.fig.text(0.06, 0.965, 'SYCL GPU DSP -- unified tool launcher',
                      fontsize=13, fontweight='bold')
        self.fig.text(0.06, 0.935,
                      'Pick an input file, then run any tool below against it.',
                      fontsize=9, color='0.35')

        self.fig.text(0.06, 0.885, 'Input file (.sigmf-data / raw IQ):', fontsize=9)
        self.input_box = TextBox(self.fig.add_axes([0.06, 0.85, 0.88, 0.04]), '',
                                  initial=initial_input or '')

        self.fig.text(0.06, 0.795, 'Offset (samples)', fontsize=9)
        self.offset_box = TextBox(self.fig.add_axes([0.06, 0.76, 0.40, 0.035]), '', initial='0')
        self.fig.text(0.50, 0.795, 'Segment duration (s)', fontsize=9)
        self.duration_box = TextBox(self.fig.add_axes([0.50, 0.76, 0.40, 0.035]), '', initial='0.005')

        buttons = [
            ('Spectrogram (interactive)', self.run_spectrogram,
             'runs iq2spectrogram on the GPU, then opens the pan/zoom explorer'),
            ('IQ snapshot', self.run_snapshot,
             'FFT + time-domain + I/Q scatter for one segment (NumPy, no GPU)'),
            ('Welch PSD', self.run_welch,
             'averaged PSD + noise floor/occupied bandwidth (SciPy, no GPU)'),
            ('Radar pulses', self.run_radar,
             'runs radar_pulses on the GPU, then plots width/PRI/PRF'),
        ]
        self.buttons = []
        y = 0.68
        for label, handler, desc in buttons:
            btn = Button(self.fig.add_axes([0.06, y, 0.40, 0.055]), label)
            btn.on_clicked(handler)
            self.buttons.append(btn)
            self.fig.text(0.50, y + 0.018, desc, fontsize=8, color='0.45', wrap=True)
            y -= 0.09

        self.fig.text(0.06, 0.29, 'Status', fontsize=10, fontweight='bold')
        self.status = self.fig.text(0.06, 0.26, 'Ready.', fontsize=8.5, family='monospace',
                                     va='top', wrap=True)

    # -- helpers --------------------------------------------------------
    def set_status(self, text, ok=True):
        self.status.set_text(text)
        self.status.set_color('black' if ok else 'firebrick')
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def resolve_input(self):
        text = self.input_box.text.strip()
        if not text:
            raise ValueError('enter an input file path above first')
        path = Path(text)
        if not path.exists():
            raise ValueError(f"'{path}' does not exist")
        return path

    def read_offset_duration(self):
        try:
            offset = int(self.offset_box.text.strip() or '0')
        except ValueError:
            raise ValueError(f"invalid offset '{self.offset_box.text}' (must be an integer)")
        try:
            duration = float(self.duration_box.text.strip() or '0.005')
        except ValueError:
            raise ValueError(f"invalid duration '{self.duration_box.text}' (must be a number)")
        if duration <= 0:
            raise ValueError('duration must be positive')
        return offset, duration

    def work_prefix(self, in_path):
        work_dir = in_path.parent / 'sycl_dsp_gui_out'
        work_dir.mkdir(parents=True, exist_ok=True)
        return work_dir / in_path.stem

    def build_binary(self, name):
        """`make`'s own binary auto-detects and is a no-op when already
        up to date, same as run_iq2spectrogram.sh."""
        result = subprocess.run(
            ['make', '-C', str(ROOT), f'build/{name}'],
            env=self.env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'failed to build {name}:\n{result.stdout}\n{result.stderr}')

    def run_gpu_tool(self, name, args):
        self.build_binary(name)
        result = subprocess.run(
            [str(BUILD / name), *args], env=self.env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'{name} failed:\n{result.stdout}\n{result.stderr}')
        return result.stdout

    def new_fig(self, figsize, title):
        fig = plt.figure(figsize=figsize)
        fig.canvas.manager.set_window_title(title)
        self.tool_figs.append(fig)
        return fig

    # -- tool handlers ----------------------------------------------------
    def run_spectrogram(self, _event=None):
        try:
            in_path = self.resolve_input()
            if in_path.suffix == '.json':
                json_path = in_path
            else:
                prefix = self.work_prefix(in_path)
                json_path = Path(f'{prefix}_spectrogram.json')
                if json_path.exists():
                    self.set_status(f'using cached spectrogram {json_path}')
                else:
                    self.set_status(f'running iq2spectrogram on {in_path.name} ...')
                    self.run_gpu_tool('iq2spectrogram',
                                       [str(in_path), '-o', str(prefix), '--no-plot'])

            store = vspec.SpectrogramStore(json_path)
            fig = self.new_fig((13, 7), 'Spectrogram')
            vspec.Viewer(store, 1400, 900, int(96e6), fig=fig)
            self.set_status(f'opened spectrogram explorer for {json_path}')
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            traceback.print_exc()

    def run_snapshot(self, _event=None):
        try:
            in_path = self.resolve_input()
            offset, duration = self.read_offset_duration()
            meta = vsnap.load_sigmf_meta(in_path)
            fs = meta.get('fs') or 20e6
            fc = meta.get('fc') or 0.0
            datatype = meta.get('datatype') or 'ci16_le'
            nsamp = max(1, int(round(duration * fs)))

            iq = vsnap.load_iq_segment(in_path, offset, nsamp, datatype)
            nsamp = iq.size
            fig = self.new_fig((16, 5), 'IQ Snapshot')
            vsnap.draw_snapshot(fig, iq, fs, fc,
                                 f'{in_path.name}  (offset={offset}, nsamp={nsamp}, fs={fs:.0f}, fc={fc:.0f})')
            self.set_status(f'IQ snapshot: {nsamp} samples at fs={fs/1e6:.3f} Msps, fc={fc/1e6:.3f} MHz')
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            traceback.print_exc()

    def run_welch(self, _event=None):
        try:
            in_path = self.resolve_input()
            offset, duration = self.read_offset_duration()
            meta = vsnap.load_sigmf_meta(in_path)
            fs = meta.get('fs') or 20e6
            fc = meta.get('fc') or 0.0
            datatype = meta.get('datatype') or 'ci16_le'
            nsamp = max(1, int(round(duration * fs)))

            iq = vsnap.load_iq_segment(in_path, offset, nsamp, datatype)
            nperseg = min(4096, iq.size)
            r = vwelch.compute_welch(iq, fs, fc, nperseg, 0.5, 'blackmanharris', 10.0, 0.0)
            fig = self.new_fig((10, 5), 'Welch PSD')
            vwelch.draw_welch(fig, r, fc, 10.0, 0.5, 'blackmanharris',
                               f'Welch PSD -- {in_path.name}\n(nperseg={r["nperseg"]})')
            self.set_status(
                f'noise floor {r["noise_floor_db"]:.1f} dB/Hz, '
                f'occupied BW {r["obw_hz"]/1e6:.3f} MHz centered {r["obw_center_hz"]/1e6:.3f} MHz')
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            traceback.print_exc()

    def run_radar(self, _event=None):
        try:
            in_path = self.resolve_input()
            offset, duration = self.read_offset_duration()
            if in_path.suffix == '.json':
                json_path = in_path
            else:
                prefix = self.work_prefix(in_path)
                json_path = Path(f'{prefix}_radar.json')
                if json_path.exists():
                    self.set_status(f'using cached radar_pulses output {json_path}')
                else:
                    self.set_status(f'running radar_pulses on {in_path.name} ...')
                    self.run_gpu_tool('radar_pulses',
                                       [str(in_path), '-o', str(prefix),
                                        '--offset', str(offset), '--duration', str(duration)])

            (iq, envelope, rising, falling, threshold, stats, fs, fc,
             off, nsamp, _out_path, title_name) = vradar.run_precomputed(json_path, None)
            fig = self.new_fig((20, 5), 'Radar Pulses')
            vradar.draw_radar(fig, iq, envelope, rising, falling, threshold, stats, fs, fc, nsamp,
                               f'{title_name}  (offset={off}, nsamp={nsamp}, fs={fs:.0f}, fc={fc:.0f})')
            self.set_status(f'{stats["n_pulses"]} pulses detected'
                             + (f', PRF={stats["prf_hz"]:.1f} Hz' if stats.get('prf_hz') else ''))
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser(description='Unified launcher for the RF-exploration tools.')
    ap.add_argument('input', nargs='?', default=None, help='input SigMF IQ file to prefill (optional)')
    args = ap.parse_args()

    Launcher(initial_input=args.input)
    plt.show()


if __name__ == '__main__':
    main()
