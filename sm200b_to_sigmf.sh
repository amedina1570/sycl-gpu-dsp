#!/usr/bin/env bash
# Convenience wrapper around the official sigmf-python converter for legacy
# Signal Hound Spike recordings (an .xml metadata file + a sibling .iq data
# file, from Spike versions before 4.0.12's native SigMF export). This repo
# does not parse that XML/.iq pair itself -- it shells out to the
# `sigmf_convert` tool from the `sigmf` PyPI package instead, since that
# converter already knows the format (interleaved 16-bit I/Q + scale factor)
# and writes real SigMF `core:` fields plus Signal-Hound-specific `spike:`
# extension fields. See https://sigmf.readthedocs.io/en/stable/converters.html
#
# If your Spike is 4.0.12 or newer, skip this script entirely -- use Spike's
# own File > Export > SigMF, then point iq2spectrogram/radar_pulses straight
# at the exported .sigmf-data file.
#
# Usage: ./sm200b_to_sigmf.sh <recording.xml> <output-basename>
#   produces <output-basename>.sigmf-data and <output-basename>.sigmf-meta
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <recording.xml> <output-basename>" >&2
  echo "  (requires a sibling <recording>.iq next to the .xml, as Spike wrote it)" >&2
  exit 1
fi

XML_IN="$1"
OUT_BASE="$2"

if [[ ! -f "$XML_IN" ]]; then
  echo "error: '$XML_IN' not found" >&2
  exit 1
fi

if ! command -v sigmf_convert >/dev/null 2>&1; then
  echo "error: 'sigmf_convert' not found on PATH." >&2
  echo "  install it with: pip install sigmf" >&2
  echo "  (https://github.com/sigmf/sigmf-python)" >&2
  exit 1
fi

exec sigmf_convert "$XML_IN" "$OUT_BASE"
