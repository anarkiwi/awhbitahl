#!/bin/sh
# usage: tools/planned_table.sh OUT_DIR  -- every curated tune and variant by tools/planned_facts.py
# against the references of out/ref, one JSON line each in OUT_DIR/table.jsonl
set -e
W=$(cd "$(dirname "$0")/.." && pwd)
G=/scratch/claude/anarkiwi/re/gravity-inversion
CL=$G/.claude/worktrees/gi-closure/out/closure
mkdir -p "$1"
"$W/tools/stack.sh" python tools/planned_facts.py --ref out/ref \
  "$CL/skydive.sid" "$CL/commando.sid" "$G/fixtures/Emomyst.sid" "$G/fixtures/Ghouls_n_Ghosts.sid" \
  "$G/fixtures/Automatas.sid" "$G/fixtures/Incoherent_Nightmare_tune_2.sid" \
  $(ls "$CL"/*.sid | grep -v '/skydive.sid\|/commando.sid\|/emomyst.sid') 2>"$1/table.err" | tee "$1/table.jsonl"
