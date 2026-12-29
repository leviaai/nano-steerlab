#!/bin/bash
# how little data and training is enough? the same search on SAEs from less data
cd /path/to/nano-kit/sae
for a in "1e6 16384 q1m" "4e6 16384 q4m"; do set -- $a
 .venv/bin/python train.py acts/b29.f16 saes/$3.pt --n $2 --limit $1 --tokens 25e6 2>&1 | tail -2
 .venv/bin/python find.py saes/$3.pt acts/b29.f16 data/train4m.bin '\b(cats?|kittens?|feline)\b' results/cat_$3.json --rows 1500000 2>&1 | cut -c1-330 | grep -E 'tokens;|cat|feline|猫'
done
