# Steer once, a cheap judge, and thresholds by position (2026-12-30)

> **Later the same day:** the numbers for a single push hold for answers without thinking. When the model thinks in French first, one push turned 2 of 8 answers, three pushes 7 of 8. What was built from this, with new tests: [`rewind` and `score`](../../steerlab/README.md#beginning-the-answer-again-rewind).

Research scripts and raw results, one greedy run each, 24 to 32 questions. They hold paths of the machine they ran on (`/workspace/myproject` is QENano, `/dev/shm` the recordings).

| File | What |
|---|---|
| `once.py`, `once.json` | French questions, English wanted: 1, 2, 3, 6 or all tokens pushed. One token: 29 of 32 answers in English, 6: 32 of 32, a system prompt: 2 of 32 |
| `hold.py`, `hold.json` | does it last: 350-word answers (13 of 16 still English at the end with one token, 16 of 16 with six), later turns (0 of 8), the strength of the one push |
| `mid.py`, `mid.json` | English to French in the middle of an answer: 1 token 2 to 4 of 24, 25 tokens 16, constant 23 |
| `open_ids.py`, `open_eval.py`, `history_edits.ids` | no vector, the first English tokens written for the model: 1, 2, 4, 8 tokens keep 14, 19, 22, 22 of 24 answers in English |
| `build_judged.py`, `proxy.py`, `proxy2.py`, `proxy.json`, `probe_judge_b20.npz` | 4,081 answers judged earlier, read once by the plain model: which cheap number agrees with the judge. A probe on block 20: AUC 0.96 to 0.97 for "right" and 0.89 to 0.94 for "clean" on concepts it was not trained on; about 0.75 for language switching |
| `gates.py`, `det.py`, `det2.py`, `det.txt` | detector designs, and a threshold of its own for the first token |
