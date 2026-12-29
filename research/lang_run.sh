#!/bin/bash
# scan of the layers around 29, then the capture at 29, then the SAE
cd /path/to/nano-kit/sae
bash capture.sh $PWD/data/scan.bin $PWD/acts/scan2 27,28,30,31 > acts/scan2.log 2>&1; grep captured acts/scan2.log | tail -1
bash capture.sh $PWD/data/lang.bin $PWD/acts/lang 29 > acts/lang.log 2>&1; grep captured acts/lang.log | tail -1
.venv/bin/python train.py acts/lang/b29.f16 saes/lang29.pt --n 16384 --k 32 --tokens 25e6 2>&1
