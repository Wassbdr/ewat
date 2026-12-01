#!/usr/bin/env bash
# Rebuild every showcase artefact from a clean clone (fixed seeds, CPU only).
#
# Requirements:
#   - Python >= 3.11 with this repo installed:  pip install ".[bench]"
#   - vhs >= 0.10 (charmbracelet/vhs) + ttyd + ffmpeg   (only for demo.gif / demo.mp4)
#   - for step 4: 4.5 GB of disk for the RCAEval archive (downloaded once, checksums verified)
#
# Outputs (showcase/):
#   results/episode.json     one synthetic episode, end to end
#   results/benchmark.json   shipped synthetic model, 500 seeded episodes
#   results/compare.json     ewat and the reference detectors, held-out split (step 4)
#   results/compare.md       the same as tables
#   poster.png               1280x720 timeline of the episode
#   showcase.json            results refreshed from the result files (role kept)
#   demo.mp4, demo.gif       terminal run of the episode, then the chart
#
# Usage: bash showcase/make_showcase.sh [--no-video] [--no-compare]
#   --no-compare keeps the committed results/compare.json (step 4 takes about 1 h on 8 threads;
#   the Merlion row is added separately, see docs/benchmark.md).
set -euo pipefail
cd "$(dirname "$0")/.."

export EWAT_MODEL="${EWAT_MODEL:-showcase/.cache/synthetic.pt}"
export PYTHONHASHSEED=0
SCENARIO=resource_leak
SEED=0
VIDEO=1
COMPARE=1
for arg in "$@"; do
  case "$arg" in
    --no-video) VIDEO=0 ;;
    --no-compare) COMPARE=0 ;;
  esac
done

echo "== 1/5 train on synthetic episodes (train seeds 10000+, dev seeds 20000+)"
ewat train

echo "== 2/5 one synthetic episode end to end ($SCENARIO, seed $SEED)"
ewat demo --scenario "$SCENARIO" --seed "$SEED" \
  --out showcase/results/episode.json --plot showcase/poster.png

echo "== 3/5 synthetic benchmark (50 episodes x 10 scenarios, seeds 0-49)"
ewat benchmark --episodes 50 --seed0 0 --out showcase/results/benchmark.json

if [[ "$COMPARE" == 1 ]]; then
  echo "== 4/5 held-out comparison with the reference detectors (RCAEval RE1/RE2 + synthetic)"
  ewat data rcaeval
  ewat compare --suite all --seeds 0 1 2 --out showcase/.cache/compare_full.json
  ewat compare --merge showcase/.cache/compare_full.json --drop-rows \
    --out showcase/results/compare.json
fi
python showcase/build_showcase_json.py

if [[ "$VIDEO" == 0 ]]; then exit 0; fi

echo "== 5/5 terminal demo (vhs) + chart reveal (ffmpeg)"
for tool in vhs ttyd ffmpeg; do
  command -v "$tool" >/dev/null || { echo "missing $tool (see header)"; exit 1; }
done
tmp=showcase/.cache
mkdir -p "$tmp"
vhs showcase/demo.tape                       # -> showcase/.cache/terminal.mp4
# terminal run, then the poster for 6 s with a fade-in
ffmpeg -y -loglevel error -i "$tmp/terminal.mp4" -loop 1 -t 6 -i showcase/poster.png \
  -filter_complex "[0:v]scale=1280:720,setsar=1,fps=25[a];[1:v]scale=1280:720,setsar=1,fps=25,fade=in:0:12[b];[a][b]concat=n=2:v=1[v]" \
  -map "[v]" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart showcase/demo.mp4
ffmpeg -y -loglevel error -i showcase/demo.mp4 \
  -vf "fps=10,scale=1024:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4" \
  showcase/demo.gif
ls -la showcase/demo.gif showcase/demo.mp4 showcase/poster.png
