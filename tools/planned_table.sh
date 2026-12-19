#!/bin/sh
# usage: GI=/path/to/gravity-inversion tools/planned_table.sh OUT_DIR  -- every curated tune and
# variant by tools/planned_facts.py against the references of out/ref, one JSON line each in
# OUT_DIR/table.jsonl; $GI (required, no default) is the gravity-inversion checkout, $CLOSURE
# its directory of curated tunes and variants
set -e
if [ -z "$GI" ] || [ -z "$1" ]; then
  echo "usage: GI=/path/to/gravity-inversion $0 OUT_DIR  (GI, the gravity-inversion checkout, must be set)" >&2
  exit 2
fi
W=$(cd "$(dirname "$0")/.." && pwd)
G=$GI
CL=${CLOSURE:-$G/out/closure}
mkdir -p "$1"
"$W/tools/stack.sh" python tools/planned_facts.py --ref out/ref \
  "$CL/skydive.sid" "$CL/commando.sid" "$CL/emomyst.sid" "$G/fixtures/Ghouls_n_Ghosts.sid" \
  "$G/fixtures/Automatas.sid" "$G/fixtures/Incoherent_Nightmare_tune_2.sid" \
  $(ls "$CL"/*.sid | grep -v "/skydive.sid\|/commando.sid\|/emomyst.sid") 2>"$1/table.err" | tee "$1/table.jsonl"
