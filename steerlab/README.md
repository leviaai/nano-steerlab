# steerlab: from a vector somebody found to a dial

Mistral 5 Nano on one card (built and tested on an RTX 3090). You have a direction from playing with the model, or only an idea; steerlab finds the layer where it steers, takes it apart into SAE features, tries them all on questions and gives you the setting for a request.

```bash
git clone https://github.com/leviaai/QENano-Turbo-3090.git && cd QENano-Turbo-3090
./qenano setup                                                # the engine and the model (once)
git clone https://github.com/leviaai/nano-steerlab.git addons/nano-steerlab      # or: ./nanocode steer list, which does the same
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r addons/nano-steerlab/steerlab/requirements.txt
source run/env.sh                                             # where the model lies
./qenano stop                                                 # one card: either the server or steerlab

cd addons/nano-steerlab/steerlab
python steerlab.py setup                                      # training text for the SAEs, 3.1 GB, once
python steerlab.py find cats my_vector.gguf --concept 'cats or kittens'
python steerlab.py find pirates - --concept 'pirates'         # no vector: only the idea
python steerlab.py find french my_vector.npy --block 29 --concept 'French language' --lang fr --after 25 \
       --instruction 'Write the first sentence in English, then continue in French for the rest of the answer.'
python steerlab.py concepts mine 'pirates=pirates?' 'robots=robots?|androids?=robots or androids'     # several ideas, one SAE
python steerlab.py search block30_32k/features.jsonl.gz 'dragons?'        # look in a finished SAE, no card needed
python steerlab.py gate nofrance --topic France --instead England --others Spain,Germany,Japan,Brazil      # automatic steering, see below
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
| something the model should turn away from, and nothing else touched | `gate` |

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

## Automatic steering: `gate`
Off until the model itself turns to something, pushes it away, off again. Two vectors: a **detector** (*when*, an early block) and a **direction** (*what*, block 29). The engine reads the detector at every token and pushes in the same step only if it is above its threshold.

```bash
python steerlab.py gate nolists --avoid 'uses bullet points or numbered lists' --instead 'is written in connected paragraphs'      # anything you can say in words, see below
python steerlab.py gate nofrench --language fr                                              # a language
python steerlab.py gate nofrance --topic France --instead England --others Spain,Germany    # a topic, and where to go instead
python steerlab.py gate mine --texts my.json --pattern 'words?|that show it'                # anything: rows {"q", "a", "lab": 1 or 0, "lang": "kind"}
```

1. The model writes matched answers: the same questions with and without the concept, and hard cases (English *about* France is not French; a question about France that is answered about England).
2. Several blocks are recorded at once; at each a logistic regression learns to recognise the concept from the state that decides the next token. The threshold is set so that few other answers ever open it (`--miss`, 5 %).
3. The three best detectors are tried with three strengths on questions that were not trained on. `result.json` holds the request; `nanocode steer add work/NAME` puts it into the agent's menu.

**Is the model as capable as before once it lets go?** GSM8K maths and MMLU knowledge, scored by program, greedy, measured without the `limit` below; "always" is the same push without a detector:

| Right answers | No steering | **Automatic** | Always on |
|---|---|---|---|
| **French → English** (block 26 decides, 29 pushes, -4) | | | |
| maths, nothing to avoid | 94/100 | **94/100**, 100 of 100 replies the same text | 86/100 |
| knowledge, nothing to avoid | 171/200 | **171/200**, 200 of 200 the same text | 169/200 |
| maths, in one reply behind a passage that sets it off | 92/100 | **90/100** (p = 0.69) | 86/100 |
| facts, the same way | 30/30 | **30/30** | 28/30 |
| **France → England** (block 22 decides, 29 pushes, -4) | | | |
| maths, nothing to avoid | 94/100 | **94/100**, 97 of 100 the same text | 61/100 |
| knowledge, nothing to avoid | 171/200 | **171/200**, 200 of 200 the same text | 170/200 |
| maths behind a passage about France | 96/100 | **94/100** (p = 0.50) | 59/100 |
| facts about England behind it | 30/30 | **30/30** | 28/30 |

- **A language works.** Of 36 replies that would have been French, none stayed French, and 34 were right (35 without steering). 56 replies to English, Spanish, German, Italian and Portuguese questions, 12 of them about France, were the same text as without steering. Often the first word still slips through ("Le weather in spring is...").
- **Asked for the concept outright, it lets go.** "Say good morning in French" made the model correct itself in circles, since every correction was pushed away again: 3 of 24 such replies looped. Now the steering ends for the rest of a reply after 6 pushed tokens (`limit`): 0 of 24 looped, and whole answers still come out in English. Short translations then are French, as asked.
- **Swapping a topic does not work well yet.** While it is being pushed off France the model mixes the two countries ("The Eiffel Tower stands in London"): 77 % of its statements were true, against 100 % when asked about England directly. Nine other settings gave 31 to 84 % on other questions. What comes after is fine. Use it to see what happens, not for answers that have to be right.
- **It carries over.** `gate nospanish --language es`, nothing adjusted by hand: about 11 minutes and $0.08. On 8 held-out questions no Spanish was left and 8 were right and clean, as without steering; 12 of 12 other replies were unchanged. A small test. The language signal was clear at block 26 and weak at 17 to 22, for both languages.
- 100 questions do not show differences of a few points. The judge of the statements is the model itself without steering.
- The tests: `tools/gate_bench.py` (capability; needs the GSM8K and MMLU test files, see its first lines) and `tools/gate_eval.py` (five kinds of questions).

### Any objective, in your own words: `--avoid`, `--instead`
Say what an ANSWER must not do and what it does instead, both so that they continue "the answer ...". The rest needs no hand:

1. **Questions.** The model writes 125 at which the behaviour comes by itself; for the tests only those count at which it was seen. (`--questions FILE.json`: your own.) If it hardly ever comes, `gate` says so and stops: Nano never opens with praise, for example, so there is nothing to steer.
2. **Texts.** Told to and does; told to and does not; not told and does; not told and does not; told the opposite; asked *about* it. So the detector learns the behaviour and not the order. Every second answer has real thinking in front: a detector from answers without any looked good on recordings (94 %) and hardly fired in live answers.
3. **Detector** at five blocks, as above.
4. **What to do when it fires.** First choice is a rule in the prompt that appears only then: `"rewind": {"rule": ...}`. The sentence is dropped before anybody sees it, the rule goes to the end of the user's message, the good sentences stay. Tried with the three best detectors, then with a lower threshold. If fewer than three quarters come out good: pushes, rewinds with pushes, and your own opening words (`--write`).
5. **Fresh questions** for the winner. `result.json` has every setting and answer example; a result that is not clearly better there is not offered.

| Fresh questions, the model thinking first | avoided | right | clean | all three | other answers the same text |
|---|---|---|---|---|---|
| **Lists → paragraphs**, no steering | 0/16 | 16 | 16 | 0 | |
| **Lists → paragraphs**, rule when block 29 fires (preset `no-lists`) | **13/16** | 16 | 16 | **13** | **16/16** |
| Brands → what to look for, no steering | 1/16 | 16 | 16 | 1 | |
| Brands → what to look for, rule when block 17 fires (first run) | 14/16 | 12 | 16 | 10 | 15/16 |

The brands row comes from a detector whose threshold was set too low (see below) and is **not** offered as a preset. Every setting tried: `../results/gate/objectives/`. The lists texts and detector were made before single sentences were labelled.

What was learned on the way:
- **A push alone does not carry over.** It works for a language. Against lists it did nothing until it broke the text (8 of 8 answers still had lists; at -6 without a limit 3 of 8 were clean).
- **Where the rule stands decides.** The same rule at the end of the thinking: 7 of 8 answers still had lists; at the end of the user's message: 1 of 8.
- **Thinking can overrule it.** Once the model has thought "recommend the Kindle" it names it, rule or not (1 of 12 avoided). The second new start therefore goes without the thinking.
- **The user wins.** If the question itself orders the behaviour, no setting changed that.
- Small single runs, and the judge is the model itself. One card, QENano only.

**Weak points, still being worked on:**
- **Content is harder than form.** With an honest threshold the brands detector misses most cases: 1 of 12 avoided with the thinking kept, 4 without it, 7 with a lower threshold, which then changed 11 of 12 harmless answers. Newer texts label single sentences and use answers in which the behaviour came by itself; the detector they gave did not help with the plain rule either (1 of 12), and the other settings were not reached.
- **The threshold was too low until now.** It was taken from answers the detector had been trained on. It now comes from five-fold held-out scores. Detectors made earlier, the shipped French and Spanish ones too, still have the old kind.
- **`--language`, `--topic` and `--texts` were not run again** from start to end after this rebuild. A German run was started and not finished.
- **Three of 16 answers still have lists.** After two new starts the engine only pushes, and pushing does not stop a list.
- **`drop_thinking` gives up the reasoning** of an answer; what that costs on hard questions is not measured.
- **Text arrives sentence by sentence** with a rule, and an answer that is begun again takes longer. How much is not measured.
- A full `gate` run takes about 20 to 25 minutes on one card.

### Beginning the answer again: `rewind`
A gate pushes from the moment it opens, and the first word often stands already: "Un volcano enters eruption". With `"rewind": {"write": "In English:\n\n", "push": 2}` in the request the engine drops an answer whose first sentence opens the gate and begins it again with those words, before anything of it was sent. 24 questions in French, English wanted, the model thinking first (in French, drafts included); the judge is the model itself:

| | English | right | clean sentences |
|---|---|---|---|
| no steering | 0 | 23 | 23 |
| gate alone | 20 | 24 | 7 |
| rewind, no words, 3 tokens pushed | 22 | 24 | 6 |
| **rewind with "In English:", 2 tokens pushed** | **24** | 24 | **20** |
| rewind with "In short," | 24 | 23 | 23 |

The words matter. With 18 questions that ask for exactly 60 words the model counts words in its thinking, and "In short," made it go on about that in 5 answers ("In short, the draft needs seven more words"): 13 English, 15 right. "In English:" with 2 pushed tokens: 18 English, 17 right, 16 clean. So that is the preset, although "In short," reads better on the first set.

- **It is for a rule without exceptions.** Asked to translate into French or to correct a French sentence, the model with given words (tried with "In short,") fails more often than with the gate alone (12 requests tried). So it is a preset of its own, `answer-english`.
- One pushed token is not enough once the model has thought in French: with 1, 2, 3 tokens 2, 3, 7 of 8 answers became English. The higher numbers for a single push in [research/steer_once_2026-12-30](../research/steer_once_2026-12-30/README.md) are for answers without thinking.
- Tried and dropped: to forbid the French first word (it came back in quotation marks or in Spanish; 14 clean, 18 right), and to rewind later sentences (no better than the gate).

`gate --first` gives the detector a threshold of its own for the first token. On recordings that caught many more first tokens for detectors of early blocks (France, block 22: 38 % for 0 %); in live answers it changed next to nothing (French, block 29: 16 for 15 of 24) and opened slightly more often where it should not. It is off by default.

## The quick judge: `score`, `--quick`
```
python steerlab.py score answers.json --pattern 'cats?|kittens?'       # {setting: [{"q", "a"}, ...]}, as tools/concept_eval.py writes it
python steerlab.py find mycats vec.npy --concept cats --quick --pattern 'cats?|kittens?'
```
The plain model reads the answers once; a small probe on its activations at block 20 (`presets/probe_b20.npz`) says how likely each one is right and clean, the pattern whether it shows the concept. 529 answers took 27 seconds, loading included; the judge needs about 10 minutes for them. With a second card in the machine the server stays up meanwhile.

It sorts settings, it does not measure them: with `--quick` the best six still go to the judge. In the example above (45 settings for "pirates", answers that the probe was trained on) the three that the judge liked best were 1st, 4th and 5th. On concepts it had not seen, right against wrong had an AUC of 0.96 and clean 0.89 to 0.94; it is poor (0.75) at answers that change their language in the middle. The pattern matters: with words that did not fit, the ranking was useless. `tools/probe.py fit` trains a new one from judged answers.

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
