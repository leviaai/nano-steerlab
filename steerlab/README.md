# steerlab: from a vector somebody found to a dial

Mistral 5 Nano on one card (built and tested on an RTX 3090). You have a direction from playing with the model, or only an idea; steerlab finds the layer where it steers, takes it apart into SAE features, tries them all on questions and gives you the setting for a request.

```bash
./qenano setup                                                # the engine and the model (once)
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r addons/steerlab/requirements.txt
source run/env.sh                                             # where the model lies
./qenano stop                                                 # one card: either the server or steerlab

cd addons/steerlab
python steerlab.py setup                                      # training text for the SAEs, 3.1 GB, once
python steerlab.py find cats my_vector.gguf --concept 'cats or kittens'
python steerlab.py find pirates - --concept 'pirates'         # no vector: only the idea
python steerlab.py find french my_vector.npy --block 29 --concept 'French language' --lang fr --after 25 \
       --instruction 'Write the first sentence in English, then continue in French for the rest of the answer.'
python steerlab.py concepts mine 'pirates=pirates?' 'robots=robots?|androids?=robots or androids'     # several ideas, one SAE
python steerlab.py search block30_32k/features.jsonl.gz 'dragons?'        # look in a finished SAE, no card needed
python steerlab.py serve                                      # the server with every result
python steerlab.py say cats_b29 'How does a car engine work?' --level 2
python steerlab.py knob 0.5                                   # turns replies that are running
```

## Which command
| You have | Use |
|---|---|
| a vector, or a style, language or behaviour | `find` |
| a few topics, and you want SAE features for them | `concepts` |
| a finished SAE with a catalogue | `search` first: it takes seconds |

**What the tests say** (48 fresh questions each; *good* = shows the concept, still answers correctly, clean sentences):

| Concept | Best plain direction, good | Best SAE choice, good | Verdict |
|---|---|---|---|
| cats | 5 | **20** | SAE clearly better (p = 0.0007) |
| pirates | 11 | 16 | no reliable difference (p = 0.38) |
| robots | 2 (a weak direction) | 13 | better than that one (p = 0.007); `find`'s stronger kind was not tested |
| ocean | 14 | 23 | SAE probably better (p = 0.02, the better of two SAE choices) |
| dragons | 5 | 10 | no reliable difference (p = 0.30) |

Over five concepts the SAE choice scored higher every time; for one the evidence is strong, for one it is fair. Dragons and robots cost much accuracy at the strength they need.
- An SAE feature steers well only if the SAE's **training text contained the concept**. In SAEs from 1M tokens of general text, 48 settings for cats and pirates gave at most 1 good answer of 8. `concepts` therefore mixes passages about each concept into the text (10 % each).
- Features are chosen by the words they **push**, not by where they fire. Given only the word "cats", this found the two features of our first cat experiment as the top two of about 17,000.
- Adding features to a finished SAE (`tools/boost.py`, 2 minutes a layer) gives good *detectors* (F1 0.82 for cat words) and weak dials. It is not part of `find` or `concepts`.

## What `concepts` does
1. Finds passages about each concept in the training downloads and mixes them with general text.
2. Lets the model write texts for the plain directions, the comparison to beat.
3. Records one block (default 29, the one that steered most strongly here) and trains a 16k SAE.
4. Per concept: the three best features, a pair, and `mix`, the plain direction reduced to features that push the concept's words.
5. Tests vectors and strengths on 12 questions, then the best plain and the two best SAE choices on 48 fresh ones, with a significance test. `result.json` holds the winner, which may be the plain direction.

Full trial (dragons and the ocean): 33 minutes, $0.23, of which 16 minutes until the vectors were ready and 17 for testing them.

## What `find` does
Full trials: cats from a vector (27 minutes, $0.18) and pirates from the word alone (24 minutes, $0.17). Both ended with a plain direction.

1. **Texts for the direction**, written by the model. A *topic* (cats): short texts about it and, in the same forms, about other things. A *style, behaviour or language* (`--instruction`): the same questions answered plainly and with it. Do not mix these up: answers told to "keep mentioning cats" gave the direction "irrelevant, metaphor, analogy".
2. **Every layer at once.** One recording holds all layers; a direction is made at each, and yours is compared with them.
3. **Which layer steers** is decided on answers, never by how well a layer recognises the concept. The best layers are tested again on 12 questions. If none clearly beats "no steering", `find` stops here, before it spends anything on an SAE.
4. **Features.** An SAE of that layer splits the direction; the smallest sets are written as vectors. Any SAE in `work/saes/b<block>_*k.pt` is reused, otherwise one is trained (1M tokens, 25M steps, about 7 minutes).
5. **Fine tuning** on 12 questions; the two best and "no steering" on 24 fresh ones. `result.json` holds the better of the two, so its numbers flatter a little. A setting that does not beat "no steering" by 5 of 24 is reported as not good enough.

An SAE helps when you want to know *what* a direction is made of or need a purer one. For steering alone, the matched-pair direction can be better; `find` tries both and keeps what works.

## Settings (environment)
`MODEL`, `STEERLAB_DATA` (default `./work`), `STEERLAB_ACTS` (recordings, 6 KB a token; `/dev/shm/x` puts them in RAM), `STEERLAB_BIN`, `STEERLAB_PORT` (18081), `STEERLAB_CPUS` (for `taskset`), `STEERLAB_DOLLARS_PER_HOUR` (prints the cost).

`sae_layers.sh TOKENS.bin 32768 100e6 26 20 30` makes large SAEs for several layers in turn and a catalogue of every feature (`tools/describe.py`).

## Good to know
- One card holds either the server or a recording; `find` switches by itself and refuses to stop a server it did not start.
- 12 and 24 questions show large effects only. Before you rely on a setting: `tools/lang_eval.py --set big` (48 questions) and `tools/stats.py`.
- The judge is the model itself without steering, and it is lenient.
- The request fields are described in `docs/advanced.md`, "Steering that changes inside a reply".
