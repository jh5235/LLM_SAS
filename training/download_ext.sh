#!/usr/bin/env bash
# External human-sound noise (training only): ESC-50, VocalSound 16k, DEMAND (PCAFETER, PRESTO, OMEETING).
# Downloads into $WORK/ext and curates them into $WORK/ext/curated/{esc50,vocalsound,demand}.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); WORK=${WORK:-$REPO/work}
mkdir -p "$WORK/ext" && cd "$WORK/ext"
get(){ [ -s "$1" ] || curl -sL --retry 5 -C - -o "$1" "$2"; }
get esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip &
get vs16k.zip "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1" &
for k in PRESTO PCAFETER OMEETING; do get ${k}_16k.zip https://zenodo.org/api/records/1227121/files/${k}_16k.zip/content & done
wait
unzip -qo esc50.zip && mkdir -p vocalsound && unzip -qo vs16k.zip -d vocalsound
for k in PRESTO PCAFETER OMEETING; do unzip -qo ${k}_16k.zip -d demand; done
python "$REPO/training/prep_ext.py"
echo "curated noise -> $WORK/ext/curated"
