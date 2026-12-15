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
import queue
import re
import shutil
import subprocess
import sys
import threading
import traceback
from pathlib import Path

# Prefer XWayland over Qt's native Wayland platform plugin: mixing vispy's
# OpenGL canvas (view_spec_vispy.py) with ordinary Qt widgets in the same
# top-level window is unreliable there -- the window can show but its
# widgets don't pick up mouse/keyboard focus properly, a sibling WSLg quirk
# to the one b9391b7 fixed for matplotlib figures. Only kicks in when a
# Wayland session is actually running and an X11 display is also available
# to fall back to (WSLg bundles XWayland) -- leaves pure-X11, Windows,
# macOS and no-XWayland setups untouched, and never overrides an explicit
# user choice.
if 'QT_QPA_PLATFORM' not in os.environ and os.environ.get('WAYLAND_DISPLAY') and os.environ.get('DISPLAY'):
    os.environ['QT_QPA_PLATFORM'] = 'xcb'

import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button

import view_iq_snapshot as vsnap
import view_welch as vwelch
import view_radar_pulses as vradar
# view_spec_vispy is imported lazily, inside _open_spectrogram, not here:
# importing it calls vispy.use(app='pyqt6'), which eagerly constructs
# vispy's Qt ApplicationBackend. Doing that before this launcher's own
# QApplication exists (i.e. at module-import time, before Launcher() ever
# creates a Figure) left every button in the launcher -- including ones
# with no GPU/vispy involvement at all, like Browse -- unresponsive to
# clicks. Deferring the import until the Spectrogram tool is actually
# opened keeps the other tools working regardless of what in vispy's Qt
# setup is causing that.

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / 'build'

# -- palette (see dataviz skill's references/palette.md: chrome & ink roles) --
INK = '#191919'            # primary text
INK_SECONDARY = '#666666'  # labels, help text
PAGE = '#f4f4f4'           # window background
SURFACE = '#ffffff'        # input/button surfaces
BORDER = '#c2c2c2'         # hairline borders
ACCENT = '#257de0'         # categorical slot 1 -- buttons, active state
ACCENT_HOVER = '#dbe9fb'
ERROR = '#dc3c3d'          # status palette: critical

ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')


def _patch_textbox_resize_bug():
    """Work around a matplotlib bug (reproduced locally against the
    installed version): TextBox._resize is wrapped with a decorator that
    unconditionally reads `event.inaxes`, but a resize_event's event object
    has no such attribute (only mouse/location events do) -- so resizing a
    window with any TextBox in it prints an AttributeError traceback on
    every resize. Harmless (matplotlib's own callback dispatch catches it
    and just logs it, nothing crashes) but alarming and pure noise. Guard
    it here instead of living with the spam."""
    orig_resize = TextBox._resize
    def safe_resize(self, event):
        if not hasattr(event, 'inaxes'):
            return
        return orig_resize(self, event)
    TextBox._resize = safe_resize


_patch_textbox_resize_bug()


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
    LABEL_GAP = 0.02  # vertical clearance between a label and the box/button below it

    def __init__(self, initial_input=None):
        self.env = acpp_env()
        self.tool_figs = []  # keep references so figures aren't garbage-collected
        self.tool_windows = []  # same, for native Qt windows (e.g. the VisPy spectrogram viewer)
        self._timers = []    # keep references so running timers aren't garbage-collected
        self._status_lines = ['Ready.']
        self._busy = False

        self.fig = plt.figure(figsize=(10, 7.6))
        self.fig.patch.set_facecolor(PAGE)
        self.fig.canvas.manager.set_window_title('sycl-gpu-dsp -- tool launcher')
        self.fig.text(0.06, 0.965, 'SYCL GPU DSP', fontsize=16, fontweight='bold', color=INK)
        self.fig.text(0.06, 0.935, 'Unified tool launcher -- pick a file, then run a tool against it.',
                      fontsize=9.5, color=INK_SECONDARY)

        self.fig.text(0.06, 0.845 + 0.042 + self.LABEL_GAP, 'Input file (.sigmf-data / raw IQ)',
                      fontsize=9, color=INK_SECONDARY)
        self.input_box = TextBox(self.fig.add_axes([0.06, 0.845, 0.76, 0.042]), '',
                                  initial=initial_input or '')
        self.input_box.ax.set_facecolor(SURFACE)
        for s in self.input_box.ax.spines.values():
            s.set_color(BORDER)
        self.input_box.text_disp.set_color(INK)
        self.browse_button = self.styled_button(0.84, 0.845, 0.10, 0.042, 'Browse...')
        self.browse_button.on_clicked(self.browse_file)

        self.offset_box = self.labeled_box(0.06, 0.745, 0.40, 0.038, 'Offset (samples)', initial='0')
        self.duration_box = self.labeled_box(0.50, 0.745, 0.40, 0.038, 'Segment duration (s)',
                                              initial='0.005')

        buttons = [
            ('Spectrogram (interactive)', self.run_spectrogram,
             'Runs iq2spectrogram on the GPU, then opens the pan/zoom explorer.'),
            ('IQ snapshot', self.run_snapshot,
             'FFT + time-domain + I/Q scatter for one segment (NumPy, no GPU).'),
            ('Welch PSD', self.run_welch,
             'Averaged PSD + noise floor/occupied bandwidth (SciPy, no GPU).'),
            ('Radar pulses', self.run_radar,
             'Runs radar_pulses on the GPU, then plots width/PRI/PRF.'),
        ]
        self.buttons = []
        y = 0.63
        row_h = 0.105
        for label, handler, desc in buttons:
            btn = self.styled_button(0.06, y, 0.40, 0.06, label)
            btn.on_clicked(handler)
            self.buttons.append(btn)
            self.fig.text(0.50, y + 0.038, desc, fontsize=8.5, color=INK_SECONDARY, wrap=True)
            y -= row_h

        status_top = y + row_h - 0.03
        self.fig.text(0.06, status_top, 'STATUS', fontsize=9, fontweight='bold', color=INK_SECONDARY)
        status_box = self.fig.add_axes([0.06, 0.03, 0.88, status_top - 0.05])
        status_box.set_facecolor(SURFACE)
        for s in status_box.spines.values():
            s.set_color(BORDER)
        status_box.set_xticks([]); status_box.set_yticks([])
        self.status = status_box.text(0.025, 0.96, 'Ready.', fontsize=9, family='monospace',
                                       va='top', ha='left', wrap=True, color=INK, clip_on=True,
                                       transform=status_box.transAxes)

    # -- widget styling helpers ------------------------------------------
    def labeled_box(self, x, y, w, h, label_text, initial=''):
        self.fig.text(x, y + h + self.LABEL_GAP, label_text, fontsize=9, color=INK_SECONDARY)
        box = TextBox(self.fig.add_axes([x, y, w, h]), '', initial=initial)
        box.ax.set_facecolor(SURFACE)
        for s in box.ax.spines.values():
            s.set_color(BORDER)
        box.text_disp.set_color(INK)
        return box

    def styled_button(self, x, y, w, h, label):
        btn = Button(self.fig.add_axes([x, y, w, h]), label,
                     color='#eaf1fc', hovercolor=ACCENT_HOVER)
        for s in btn.ax.spines.values():
            s.set_color(ACCENT)
        btn.label.set_color(ACCENT)
        btn.label.set_fontweight('bold')
        btn.label.set_fontsize(10)
        return btn

    def browse_file(self, _event=None):
        """Open a native file picker (via tkinter, independent of whichever
        matplotlib backend the figure itself is using) and fill the result
        into the input box. tkinter ships with the stdlib but isn't
        guaranteed to be installed/working everywhere (headless setups,
        some minimal distros) -- fall back to a clear status message
        rather than crashing the whole launcher."""
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            self.set_status('error: tkinter is not installed -- type the path in manually', ok=False)
            return
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askopenfilename(
                title='Select an IQ file',
                filetypes=[('SigMF data', '*.sigmf-data'), ('All files', '*.*')])
            root.destroy()
        except Exception as e:
            self.set_status(f'error: file picker unavailable ({e}) -- type the path in manually', ok=False)
            return
        if path:
            self.input_box.set_val(path)
            self.set_status(f'selected {path}')

    # -- helpers --------------------------------------------------------
    STATUS_SCROLLBACK = 18  # roughly what the status panel's height fits

    def set_status(self, text, ok=True):
        """Replace the status console with a single line -- the result of
        something that already finished (or an immediate validation
        error)."""
        self._status_lines = [text]
        self._redraw_status(ok)

    def append_status(self, text, ok=True):
        """Add a line to the status console without clearing what's there --
        used while a subprocess is streaming output, so a long-running GPU
        pass shows its own progress instead of the window just looking
        frozen until it's done."""
        self._status_lines.append(text)
        self._status_lines = self._status_lines[-self.STATUS_SCROLLBACK:]
        self._redraw_status(ok)

    def _redraw_status(self, ok):
        self.status.set_text('\n'.join(self._status_lines))
        self.status.set_color(INK if ok else ERROR)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def set_buttons_enabled(self, enabled):
        for btn in self.buttons:
            btn.set_active(enabled)
            btn.ax.set_facecolor('#eaf1fc' if enabled else '#e8e8e8')
            btn.label.set_color(ACCENT if enabled else '0.6')
        self.fig.canvas.draw_idle()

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

    def run_pipeline(self, steps, on_success, on_fail=None):
        """Run a sequence of commands (e.g. `make build/x` then `build/x
        ...`) without blocking the GUI event loop: each command's
        stdout/stderr streams into the status console line-by-line as it
        arrives, instead of the window just sitting there looking frozen
        until a long GPU pass finishes. A background thread only reads the
        subprocess's pipe -- it never touches the canvas; a matplotlib
        timer polls a queue on the GUI thread and does the actual status
        update/redraw, which is the only thread-safe way to do this across
        backends (Qt/Tk/GTK all have their own event loop the timer hooks
        into). Calls on_success() once every step exits 0, else on_fail(
        returncode) on the first non-zero exit (or failure to even start).
        """
        remaining = list(steps)

        def run_next():
            if not remaining:
                on_success()
                return
            args = remaining.pop(0)
            self.append_status(f'$ {" ".join(args)}')
            try:
                proc = subprocess.Popen(args, env=self.env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1)
            except OSError as e:
                self.append_status(f'error: failed to start {args[0]}: {e}', ok=False)
                if on_fail:
                    on_fail(-1)
                return

            line_queue = queue.Queue()

            def reader():
                for line in proc.stdout:
                    line_queue.put(line.rstrip('\n'))
                line_queue.put(None)  # sentinel: stdout closed

            threading.Thread(target=reader, daemon=True).start()

            timer = self.fig.canvas.new_timer(interval=80)
            self._timers.append(timer)
            state = {'eof': False}

            def poll():
                while True:
                    try:
                        line = line_queue.get_nowait()
                    except queue.Empty:
                        break
                    if line is None:
                        state['eof'] = True
                        break
                    line = ANSI_ESCAPE_RE.sub('', line)
                    if line:
                        self.append_status(line)
                if state['eof'] and proc.poll() is not None:
                    timer.stop()
                    self._timers.remove(timer)
                    if proc.returncode == 0:
                        run_next()
                    else:
                        self.append_status(
                            f'error: command failed (exit {proc.returncode}): {" ".join(args)}', ok=False)
                        if on_fail:
                            on_fail(proc.returncode)

            timer.add_callback(poll)
            timer.start()

        run_next()

    def run_gpu_tool(self, name, args, on_success, on_fail=None):
        """`make`'s own binary target auto-detects and is a no-op when
        already up to date, same as run_iq2spectrogram.sh -- then the
        binary itself, both streamed through run_pipeline()."""
        self.run_pipeline(
            [['make', '-C', str(ROOT), f'build/{name}'],
             [str(BUILD / name), *args]],
            on_success, on_fail)

    def new_fig(self, figsize, title):
        fig = plt.figure(figsize=figsize)
        fig.canvas.manager.set_window_title(title)
        self.tool_figs.append(fig)
        # plt.figure() only auto-shows a new window when matplotlib is in
        # "interactive mode" (plt.ion()), which this app never enables --
        # it runs its one and only blocking plt.show() from main() before
        # any of these figures exist. Without this, a figure created later
        # from a button callback (even after a successful run -- the
        # status console reports it opened) is fully rendered internally
        # but its window is simply never mapped on screen. Figure.show()
        # is the documented fix for exactly this "GUI app with its own
        # already-running event loop" case.
        fig.show(warn=False)
        return fig

    # -- tool handlers ----------------------------------------------------
    def run_spectrogram(self, _event=None):
        if self._busy:
            self.set_status('a tool is already running -- wait for it to finish', ok=False)
            return
        try:
            in_path = self.resolve_input()
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            return

        if in_path.suffix == '.json':
            self._open_spectrogram(in_path)
            return

        prefix = self.work_prefix(in_path)
        json_path = Path(f'{prefix}_spectrogram.json')
        if json_path.exists():
            self.set_status(f'using cached spectrogram {json_path}')
            self._open_spectrogram(json_path)
            return

        self._busy = True
        self.set_buttons_enabled(False)
        self.set_status(f'running iq2spectrogram on {in_path.name} ...')

        def done():
            self._busy = False
            self.set_buttons_enabled(True)
            self._open_spectrogram(json_path)

        def failed(_code):
            self._busy = False
            self.set_buttons_enabled(True)

        self.run_gpu_tool('iq2spectrogram', [str(in_path), '-o', str(prefix), '--no-plot'],
                           on_success=done, on_fail=failed)

    def _open_spectrogram(self, json_path):
        try:
            import view_spec_vispy as vspec
            store = vspec.SpectrogramStore(json_path)
            # Own top-level Qt window, not a new_fig() matplotlib figure --
            # the GPU-accelerated viewer owns a VisPy canvas, not a Figure.
            # Shares this app's already-running QApplication (matplotlib's
            # qtagg backend created it), so no second event loop is needed.
            win = vspec.VispyViewerWindow(store, 1400, 900, int(96e6))
            win.setWindowTitle(f'Spectrogram (GPU) -- {json_path.name}')
            self.tool_windows.append(win)
            win.show()
            win.raise_()
            win.activateWindow()
            self.append_status(f'opened spectrogram explorer for {json_path}')
        except Exception as e:
            self.append_status(f'error: {e}', ok=False)
            traceback.print_exc()

    def run_snapshot(self, _event=None):
        if self._busy:
            self.set_status('a tool is already running -- wait for it to finish', ok=False)
            return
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
        if self._busy:
            self.set_status('a tool is already running -- wait for it to finish', ok=False)
            return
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
        if self._busy:
            self.set_status('a tool is already running -- wait for it to finish', ok=False)
            return
        try:
            in_path = self.resolve_input()
            offset, duration = self.read_offset_duration()
        except Exception as e:
            self.set_status(f'error: {e}', ok=False)
            return

        if in_path.suffix == '.json':
            self._open_radar(in_path)
            return

        prefix = self.work_prefix(in_path)
        json_path = Path(f'{prefix}_radar.json')
        if json_path.exists():
            self.set_status(f'using cached radar_pulses output {json_path}')
            self._open_radar(json_path)
            return

        self._busy = True
        self.set_buttons_enabled(False)
        self.set_status(f'running radar_pulses on {in_path.name} ...')

        def done():
            self._busy = False
            self.set_buttons_enabled(True)
            self._open_radar(json_path)

        def failed(_code):
            self._busy = False
            self.set_buttons_enabled(True)

        self.run_gpu_tool(
            'radar_pulses',
            [str(in_path), '-o', str(prefix), '--offset', str(offset), '--duration', str(duration)],
            on_success=done, on_fail=failed)

    def _open_radar(self, json_path):
        try:
            (iq, envelope, rising, falling, threshold, stats, fs, fc,
             off, nsamp, _out_path, title_name) = vradar.run_precomputed(json_path, None)
            fig = self.new_fig((20, 5), 'Radar Pulses')
            vradar.draw_radar(fig, iq, envelope, rising, falling, threshold, stats, fs, fc, nsamp,
                               f'{title_name}  (offset={off}, nsamp={nsamp}, fs={fs:.0f}, fc={fc:.0f})')
            self.append_status(f'{stats["n_pulses"]} pulses detected'
                                + (f', PRF={stats["prf_hz"]:.1f} Hz' if stats.get('prf_hz') else ''))
        except Exception as e:
            self.append_status(f'error: {e}', ok=False)
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser(description='Unified launcher for the RF-exploration tools.')
    ap.add_argument('input', nargs='?', default=None, help='input SigMF IQ file to prefill (optional)')
    args = ap.parse_args()

    Launcher(initial_input=args.input)
    plt.show()


if __name__ == '__main__':
    main()
