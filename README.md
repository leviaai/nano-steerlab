# nano-steerlab: from a direction to a dial, on Mistral 5 Nano

Sparse autoencoders (SAEs), steering vectors and a steering dial that works **inside** a reply, for Mistral 5 Nano (95B-A7B) on one RTX 3090. The experiments:

1. **Cat on the brain**: find the "cat" feature, turn it up until cats sneak into unrelated answers.
2. **The French dial**: at an exact token of an English answer, turn the language to French and keep the content right.
3. **More concepts**: pirates, robots, dragons and the ocean, and when an SAE beats a plain direction.

## Use the steers

| You have | Do |
|---|---|
| [QENano Turbo 3090](https://github.com/leviaai/QENano-Turbo-3090) | `nanocode steer` shows the menu; `nanocode steer avoid-french` turns one on |
| llama.cpp or QEngine | [engines/README.md](engines/README.md): a file for your engine with one command, tested strengths, and the small patch llama.cpp needs |
| an idea for a new steer | [steerlab](steerlab/README.md): from a word or a vector to a tested setting |

| Steer | What it does | Where |
|---|---|---|
| `avoid-french`, `avoid-spanish` | off until the model starts to write the language, pushes it to English, off again | QENano |
| `answer-english` | an answer that begins in French is begun again in English, before you see it. Only where French is never wanted | QENano |
| `french` | answers go over to French | QENano, llama.cpp, QEngine |
| `cats`, `ocean` | cats or the sea on the brain | QENano; elsewhere only as a demonstration |

| Folder | Holds |
|---|---|
| `presets/`, `steer.py` | the ready steers and the menu behind `nanocode steer` |
| `engines/` | export and instructions for other engines |
| `steerlab/` | the toolkit that makes steers and SAEs, runs on QENano |
| `vectors/` | every vector of the experiments |
| `results/`, `research/` | every raw answer and score, and the scripts of the way there |

The SAEs are on Hugging Face: `Levia-AI/mistral-5-nano-saes`. All steering of QENano lives here since 2026-12-30; the engine keeps only the code that pushes a vector.

## The French dial

48 questions that were not used for tuning, about 70 words an answer, the dial at token 25, waiting for the end of the sentence. One greedy run each; a judge (the same model, not steered) checks every answer. Ranges: 95 %.

| Setting | ends in French | facts right | clean language |
|---|---|---|---|
| no steering | 0 | 46 (86-99 %) | 47 |
| random direction, same strength | 0 | 44 (80-97 %) | 48 |
| **matched-pair direction, strength 5** | **48** (93-100 %) | **44** (80-97 %) | 19 (27-54 %) |
| the same, as a floor (`level` 2.5) | 47 | 44 | 20 |
| the same, 12 tokens at 5, then 3 | 48 | 40 | 19 |
| direction from French web pages, 5 | 45 | 36 (61-85 %) | 8 |
| one SAE feature (#3716), 5 | 44 | 38 (66-88 %) | 15 |
| no steering, asked for French in the prompt | 46 | 45 | 29 (46-73 %) |

- **Where it turns:** exactly where it is told to. In all 48 answers every token before the point (25) is the same as without steering; the first difference comes at token 26 at the earliest, 33 in the median (it waits for the end of the sentence).
- **Quality:** facts are as good as without steering, within the noise of 48 questions (44 against 46, p = 0.62). The language is not: some English words stay and the first word behind the switch is sometimes garbled. Asking in the prompt is cleaner (29 against 19).
- **What made the difference was the direction, not the way it is applied.** A constant push, kick-then-hold and a floor are equal within noise. A direction from *matched pairs* (the same question answered in English, and with a switch to French) beats one from French web pages: 44 against 36 with the facts right.

> *"The burning gases push pistons down, turning a crankshaft. [...] Le moteur convertit ainsi l'énergie chimique du carburant en énergie mécanique pour faire avancer la voiture."*

### What did not work
- Picking the layer by how well it *recognises* French. Block 26 separates French tokens perfectly (AUC 0.999) and does nothing when steered; block 29 (0.97) works. Only steering tells.
- Several layers at once: worse, four layers broke 11 of 12 answers.
- Letting go after a short nudge: the model returns to English within a few tokens.
- More strength: above 5, facts get worse and the language does not get cleaner.
- SAE features for the matched-pair direction: 64 features of an SAE trained on web text reach a cosine of only 0.54.

## Cat on the brain

32 unrelated questions; the judge ignores the cats. The strengths were chosen on these same questions, so read this one as a demonstration.

| Steering | answers with cats | still correct | both |
|---|---|---|---|
| off | 0 | 32 | 0 |
| simple cat vector (difference of means) | 13 | 17 | 3 |
| SAE feature "cat" (#9203) | 16 | 23 | 8 |
| **"cat" + "animals" (#6729)** | **21** | **25** | **14** |
| look-alike #4816 (the letters c-a-t) | 0 | 1 | 0 |

> *"Canberra [...] was chosen as a compromise between rival cats Sydney and Melbourne."*

Choose features by what they **push** (their direction through the output matrix), not by what they fire on: #4816 tells cat texts apart perfectly and gives no cats.

## More concepts, and when an SAE is worth it

48 fresh questions per concept, none used for choosing settings. *Good*: the concept shows, the answer is still right and the sentences are clean.

| Concept | Setting | shows it | still right | clean | good |
|---|---|---|---|---|---|
| cats | plain direction, block 32 | 12 | 44 | 39 | 5 |
| cats | **SAE features #9203 + #6729** | 37 | 36 | 36 | **20** |
| pirates | plain direction, block 27 | 20 | 40 | 40 | 11 |
| pirates | SAE trained with pirate text, `mix` | 40 | 30 | 36 | 16 |
| robots | plain direction from the same recording | 18 | 9 | 35 | 2 |
| robots | SAE trained with robot text, two features | 48 | 17 | 36 | 13 |
| ocean | plain direction from matched texts, block 29 | 20 | 42 | 44 | 14 |
| ocean | SAE trained with ocean text, two features | 28 | 45 | 44 | **23** |
| dragons | plain direction from matched texts, block 29 | 29 | 17 | 38 | 5 |
| dragons | SAE trained with dragon text, `mix` | 35 | 24 | 31 | 10 |

- **Cats:** the SAE is clearly better (better on 17 questions, worse on 2, p = 0.0007).
- **Pirates:** no reliable difference (p = 0.38).
- **Robots:** better than a plain direction that was weak (p = 0.007). The stronger kind, made from matched texts, was not tested for robots.
- **Ocean:** probably better (23 against 14, p = 0.02, the better of two SAE choices). **Dragons:** no reliable difference (10 against 5, p = 0.30). Both come from one run of `steerlab.py concepts`: 33 minutes, $0.23.
- Over all five concepts the SAE choice scored higher, with strong evidence for cats only.
- The SAE's training text has to contain the concept. Features from general 1M-token SAEs gave at most 1 good answer of 8 in 48 settings.
- Adding features to a finished SAE makes good detectors and weak dials.

`steerlab.py concepts` does this for any list of topics. Raw answers: `results/concepts/`.

## Cost (one RTX 3090 at $0.414 an hour, measured)

| Step | |
|---|---|
| recording activations | 7,000 tokens/s behind block 29 (only the blocks that are needed are loaded); 4,550 with all blocks, ten layers at once |
| training, 16k features | 126,000 tokens/s |
| an SAE from 1M tokens / 25M steps | about 7 minutes, $0.05; explained variance 0.623 against 0.658 with 4M / 64M |
| searching a trained SAE for a concept | about 30 seconds; with a catalogue 3 seconds, no card |
| a general SAE with 32,768 features, 8.2M tokens / 100M steps, and its catalogue | 40-48 minutes, $0.28-0.33 a layer |

## Limits
The judge is the steered model itself without steering, and lenient. One greedy run per question. One model, one precision (int8 GDP). "Clean" is a strict reading of mixed-language text; even prompted answers pass only 60 %.

The vectors derive from Mistral 5 Nano (Mistral 5 Ecosystem Open-Weight License, attribution notice: 2026 - Mistral).

## Automatic steering (2026-12-29)
Off until the model itself turns to something, pushes it away, off again. Method, numbers and limits: [steerlab/README.md](steerlab/README.md#automatic-steering-gate). Every question, answer and score: `results/gate/` (`bench_*`: maths, knowledge and facts with nothing to avoid and behind a steered passage; `eval_french`: five kinds of questions; `dev_moved`: the settings tried against mixed-up facts; `spanish_result`: the one-command run; `france_vectors/`: the experimental France to England pair).
