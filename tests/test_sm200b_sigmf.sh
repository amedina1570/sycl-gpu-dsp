#!/usr/bin/env bash
# Integration smoke test for ingesting a Signal Hound SM200B capture.
#
# We don't have a real SM200B/Spike export to test against, so this builds a
# synthetic `.sigmf-data`/`.sigmf-meta` pair that mimics what Spike 4.0.12+'s
# native SigMF export (or the `sigmf_convert`/`signalhound_to_sigmf` tool
# from the official sigmf-python package, for older XML+.iq recordings)
# actually writes: a `ci16_le` dataset, a `captures` array carrying
# `core:frequency`, and a vendor `spike:` extension namespace carrying
# fields like `spike:reference_level_dbm` / `spike:scale_factor_mw` that
# this repo does not read. The point of this test is to confirm our minimal
# `.sigmf-meta` scraper (src/sigmf_meta.hpp) picks out `core:sample_rate` /
# `core:frequency` / `core:datatype` correctly and is unbothered by the
# extra vendor fields sitting around them -- i.e. a real Spike export should
# "just work" with no new ingestion code, which is what the README promises.
#
# Needs g++ (none here) and the acpp toolchain + GPU; source
# env/acpp-env.sh first.
#
# Usage: ./tests/test_sm200b_sigmf.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

pass=0
fail=0
check() {
  if [[ "$1" -eq 0 ]]; then echo "  OK: $2"; pass=$((pass+1));
  else echo "  FAIL: $2"; fail=$((fail+1)); fi
}

if ! command -v acpp >/dev/null 2>&1; then
  echo "acpp not found on PATH -- run 'source env/acpp-env.sh' first" >&2
  exit 1
fi
if ! python3 -c "import numpy" >/dev/null 2>&1; then
  echo "python3 + numpy required to generate the synthetic test file" >&2
  exit 1
fi

echo "--- building iq2spectrogram ---"
make -C "$ROOT" "$BUILD/iq2spectrogram"
export LD_LIBRARY_PATH="$(make -C "$ROOT" -s print-cuda-path)/lib64:${LD_LIBRARY_PATH:-}"

echo "--- generating synthetic Spike-style ci16_le capture (tone at bin 210, fc=2.44 GHz) ---"
python3 -c "
import numpy as np
rng = np.random.default_rng(0)
nsamp = 200_000
tone = 0.3 * np.cos(2 * np.pi * 210 * np.arange(nsamp) / 8192.0)
noise = rng.normal(0, 0.02, nsamp)
i = np.clip((tone + noise) * 30000, -32767, 32767).astype(np.int16)
q = np.zeros(nsamp, dtype=np.int16)
iq = np.empty(nsamp * 2, dtype=np.int16)
iq[0::2] = i
iq[1::2] = q
iq.tofile('$WORK/IQ.sigmf-data')
"

# Metadata shaped like a real Spike/sigmf_convert SM200B export: core fields
# iq2spectrogram actually reads, a spike: extension namespace it does not,
# and a core:sample_start/core:frequency capture segment.
cat > "$WORK/IQ.sigmf-meta" <<'EOF'
{
  "global": {
    "core:datatype": "ci16_le",
    "core:sample_rate": 40000000,
    "core:version": "1.0.0",
    "core:extensions": [{"name": "spike", "version": "1.0.0", "optional": true}],
    "spike:reference_level_dbm": -10.0,
    "spike:scale_factor_mw": 0.0001,
    "spike:if_bandwidth_hz": 40000000,
    "spike:iq_filename": "recording.iq"
  },
  "captures": [
    { "core:sample_start": 0, "core:frequency": 2440000000 }
  ],
  "annotations": []
}
EOF
cat "$WORK/IQ.sigmf-meta"

echo "--- running iq2spectrogram against the Spike-style sidecar (no --fs/--fc flags) ---"
"$BUILD/iq2spectrogram" "$WORK/IQ.sigmf-data" --no-plot -o "$WORK/spec" > "$WORK/run.log" 2>&1
cat "$WORK/run.log"

grep -q "fs=40000000" "$WORK/run.log"
check $? "fs picked up from core:sample_rate despite the spike: extension fields"
grep -q "fc=2440000000" "$WORK/run.log"
check $? "fc picked up from the capture segment's core:frequency"
grep -q "datatype=ci16_le" "$WORK/run.log"
check $? "datatype picked up from core:datatype"

echo "--- checking recovered tone bin ---"
python3 -c "
import numpy as np, sys
NFFT = 8192
spec = np.fromfile('$WORK/spec_spectrogram.bin', dtype=np.float32).reshape(-1, NFFT)
peak = spec[0].argmax()
expected = {NFFT // 2 - 210, NFFT // 2 + 210}
sys.exit(0 if peak in expected else 1)
"
check $? "iq2spectrogram recovers the known tone from the synthetic Spike-style capture (bin $((8192 / 2))±210)"

echo
echo "pass=$pass fail=$fail"
[[ "$fail" -eq 0 ]]
