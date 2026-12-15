#!/usr/bin/env bash
# Reproduce everything (M2 Max, 32 GB). Labels for hunch's 1,000 problems ship in static/.
set -euo pipefail
python scripts/prepare.py                       # MATH text for the 1,000 problems (~1 min)
python scripts/states.py                        # last-prompt-token states, all layers (~1.5 min)
python scripts/directions.py                    # hard-minus-easy direction, layer chosen on validation
# pilot (24 training problems, run first): python scripts/steer_generate.py --conditions "hard:-8,-4,-2,0,2,4,8" \
#        --splits train --ids static/pilot_ids.txt --max-tokens 1024 --out data/pilot.jsonl
python scripts/steer_generate.py --conditions "hard:0,2,-2;rand0:4,-4;hard:4,-4,1,-1;rand1:4,-4;rand0:2,-2" \
       --splits val,test --max-tokens 1024 --chunk 100 --batch 64 --out data/main.jsonl   # ~90 min, resumable
python scripts/readout.py                       # manipulation check (~6 min)
python scripts/fluency.py                       # text-quality guard on 100 problems (~8 min)
gzip -9 -c data/main.jsonl > results/generations.jsonl.gz   # shipped copy of the generations
python scripts/analyze.py
python scripts/figures.py
python scripts/viewer.py
