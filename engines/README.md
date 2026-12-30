# The steers in other engines

The steers of this repository were made with [QENano Turbo 3090](https://github.com/leviaai/QENano-Turbo-3090). This is what works elsewhere, tested with Mistral 5 Nano on 2026-12-30.

| Engine | Works | How |
|---|---|---|
| **QENano** | everything, also *auto* (off until a detector fires) and start in the middle of a reply | `nanocode steer` |
| **[QEngine](https://github.com/bpx03/QEngine)** 2.7.3, unmodified | `french`, `cats`, `ocean` as a constant push on the whole prompt and reply, chosen per request. Checked on two cards | [below](#qengine) |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (1c95548, 2026-12-31), with a patch of 4 lines | the same three, for the whole server. **Without the patch the vector is loaded and does nothing**: the replies were the same text, and there was no warning | [below](#llamacpp) |
| Programs built on llama.cpp (LM Studio, Ollama, KoboldCpp ...) | not tested. They need the patch in the llama.cpp they contain, and a way to pass a control vector | |
| Engines that run Nano as PyTorch modules (Transformers, ExLlamaV3) | `nano_hook.py`, **not tested with the model yet** | [below](#pytorch) |
| vLLM | not yet. The published builds (0.36.0 and the nightly of 2026-12-30) could not load Nano here; its main branch has the model, without steering | |
| SGLang | not yet. Steering is a proposal ([#53239](https://github.com/sgl-project/sglang/pull/53239)). It adds a vector to a layer's output, which for Nano is its three streams: that is another push than the one tested here | |

**Automatic steers** (`avoid-french`, `avoid-spanish`) exist in QENano only: they need a detector that is read at every token. `export.py` refuses them, since the same vector as a constant push would act on every answer.

## Use lower strengths

QENano leaves the prompt and the thinking alone and starts in the answer. The others push from the first token of the prompt, also while the model thinks, and at full strength the thinking often never ends. Eight questions each in llama.cpp (`UD-IQ2_XXS`, greedy, thinking effort low, at most 700 tokens). *Good*: finished, shows the concept and has the right fact in it, judged by word lists:

| Strength | french: finished / good | cats: finished / good | ocean: finished / good |
|---|---|---|---|
| 0 (off) | 8 / 0 | 8 / 0 | 8 / 0 |
| 0.3 | 8 / 0 | 8 / 0 | 8 / 0 |
| 0.45 | 7 / 6 | 7 / 0 | 8 / 0 |
| **0.6** | **7 / 7** | 8 / 0 | 8 / 0 |
| 0.75 | 4 / 4 | 8 / 1 | 8 / 1 |
| 0.85 | | 6 / 1 | 7 / 3 |
| 1.0 | | 4 / 4 | 6 / 4 |
| 1.2 | | 1 / 0 | 1 / 1 |

- **`french` works well at 0.6.** `cats` and `ocean` only show at strengths where a quarter to half of the replies do not finish: a demonstration, not for use.
- Eight questions show large effects only. 1 is the strength tested in QENano, where it acts on the answer alone.

## Get a file

```bash
git clone https://github.com/leviaai/nano-steerlab.git && cd nano-steerlab
pip install numpy
python engines/export.py list
python engines/export.py french --to llama.cpp        # french.gguf, and the command that uses it
```

It also takes the path of any vector here: `python engines/export.py vectors/pirates/pirates_m29_mix.gguf --to llama.cpp`. The scale is in the file, so the strengths above are the engine's own scale.

## llama.cpp

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git apply ../nano-steerlab/engines/llama.cpp/nemochonk-control-vector.patch
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-server
build/bin/llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf -ngl 99 \
    --control-vector-scaled french.gguf:0.6 --control-vector-layer-range 29 29
```

The patch adds the vector to what a block's last part puts out, before that is written into Nano's three residual streams, which is where QENano adds it. With the patch and no vector the replies were the same text as without the patch. Use a file from `export.py`: the originals contain a direction for block 0, which llama.cpp refuses.

## QEngine

```bash
python engines/export.py french --to qengine --out my-steers
QE_STEER_DIR=$PWD/my-steers QE_STEER_DEFAULT=off ...the usual start of the server...
```

Then in a request `"steering": {"vector": "pair_b29", "scale": 3}`. At 3 and at 5 the answers were French and right in a quick look at two questions each. At 2.5 `cats` answered a question about car engines with a text about cats. The fields `after`, `snap`, `level`, `when` are QENano's and are refused there.

## PyTorch

```python
from nano_hook import steer                         # engines/nano_hook.py;  python engines/export.py french --to safetensors
dial = steer(model, "french.safetensors", scale=0.6)
dial.scale = 0; dial.remove()
```

Written against the code of the [Transformers pull request](https://github.com/huggingface/transformers/pull/52217) for Nano and of ExLlamaV3 1.7.6. If you try it, please say how it went.

## For another engine

Nano has 40 blocks (`hybrid_layer_pattern`: a mixer with the experts or MLP behind it is one block, although Mistral counts 72 layers). The vectors belong to block 29, counted from 0. Add `scale * vector` to the output of its experts (3,072 numbers a token), before the weights with which it is written into the three streams.
