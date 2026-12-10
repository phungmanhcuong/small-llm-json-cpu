# tiny-train: train the tiny model from scratch, and nothing else

This folder holds only the source code that trains the project's tiny language model from random weights. It has
the same code twice, once in each language of the repo:

- [`java/`](java/): Java 17, no libraries (JUnit only for the tests).
- [`python/`](python/): Python with NumPy, no other library (pytest only for the tests).

Both are **pruned copies** of the full versions: the Java one of the repo's [`java/`](../java/) folder, the Python
one of the [`smalljson/`](../smalljson/) package with `train.py`. The code was copied, not rewritten, and the
packages, classes and modules keep their names, so every file here maps 1:1 onto the full version.

| | Copied from | Kept | Full version |
|---|---|---|---|
| Java | `java/` at commit `7dad7a5` (main), and `NewModel.java` from commit `48fce95` (branch `dynamic-conv`) | 87 source files, 6,754 lines, 1 test class | 117 source files, 10,491 lines (123 files on `dynamic-conv`), 30 test classes |
| Python | `smalljson/` and `train.py` at commit `7dad7a5` (main), and `new_model.py` from commit `48fce95` (branch `dynamic-conv`) | 41 modules, 2,072 lines, 2 scripts | 54 modules, 3,657 lines (56 on `dynamic-conv`), 8 scripts |

**Kept:** the tokenizer, the weight files (safetensors, `config.json`, `arch.json`, `run.json`: the same formats as
the full version), the hand-written engine that finds gradients, the dense model, the loss on the answer's tokens
only, the batches, AdamW, gradient clipping, the learning-rate schedule, the run log, the training loop, and two
jobs: `new-model` and `train`.

**Left out:** the looped, MoE and dynconv kinds, the Gemini checker, the data maker, testing (writing answers and
scoring them), `try`, `export`, the results tables and the lessons. Options that only served those are gone too
(`--arch`, `--loops`, `--experts`, `--balance`, `--train-layers`, the download of SmolLM2, the sizes `small` and
`smollm` of `new-model`). To test a trained model, use the full version's `evaluate` or `try` on the saved folder:
the folder format is the same.

## The tiny model

A Llama-type transformer, as SmolLM2 but small: 49,152 tokens (SmolLM2's tokenizer), 96 numbers per token, 4 layers,
4 query heads and 2 key/value heads of 24 numbers each, a SwiGLU feed-forward part 256 wide, RMSNorm, rotary
positions (theta 100,000), and an output layer tied to the token table. That is 5,124,960 weights, 4,718,592 of
them in the token table. A new model starts with every weight table drawn at random (mean 0, spread 0.02) and the
norms at 1.

## The file map: which file does which training step

Read the two core pages first; every other file is a detail of one of their steps.

| Training step | Java (`java/src/main/java/smalljson/`) | Python (`python/smalljson/`) |
|---|---|---|
| The jobs | `Main`, `support/cli/NewModel`, `support/cli/Train`, `Arguments` | `new_model.py`, `train.py` (next to the package) |
| A new model: sizes and random start | `support/cli/NewModel`, `parts/layers/Init`, `parts/model/ModelConfig` | `new_model.py`, `parts/layers/init.py`, `parts/model/config.py` |
| The training loop, one step, the loss, an example as tokens | `core/Training` (`fineTune`, `step`, `loss`, `encode`) | `core/training.py` (`fine_tune`, `step`, `loss`, `encode`) |
| How the model computes | `core/Model` (`hiddenStates`, `block`, `scores`) | `core/model.py` (`hidden_states`, `block`, `scores`) |
| The task, an example, the prompt text | `parts/data/Task`, `Answer`, `Example`, `PromptFormat` | `parts/data/task.py`, `prompt.py` |
| Text to token numbers | `parts/tokenizer/ByteLevelBpeTokenizer`, `PieceSplitter`, `ByteAlphabet` | `parts/tokenizer/tokenizer.py` |
| Batches: which examples go together, padding, the answer-only labels | `parts/training/Batcher`, `Batch` | `parts/training/batcher.py`, `batch.py` |
| The token table (embedding) and the tied output layer | `parts/layers/Embedding`, `Linear`, `parts/model/LanguageModel` | `parts/layers/layers.py`, `parts/model/language_model.py` |
| The layers: norm, attention, feed-forward | `parts/model/Backbone`, `Block`, `RMSNorm`, `Attention`, `FeedForward` | `parts/model/backbone.py`, `block.py`, `rms_norm.py`, `attention.py`, `feed_forward.py` |
| Rotary positions, the causal mask | `parts/model/RotaryEmbedding`, `parts/values/Angles`, `Positions`, `CausalMask`, `AttentionMask` | `parts/model/rotary_embedding.py` (NumPy arrays; the mask is inside `functions.attention`) |
| Each operation with its gradient: linear, embedding, RMSNorm, SiLU, rotary, grouped-query attention, cross-entropy | `parts/layers/Functions` | `parts/layers/functions.py` |
| Tensors and `backward()` | `math/Tensor`, `Shape`, `Broadcast` | `math/tensor.py` |
| Matrix multiply, threads | `math/Matrix`, `MatMul`, `VectorMatMul`, `Threads` | NumPy |
| Clipping and AdamW | `parts/training/AdamW` (`clipGradNorm`), `PlainAdamW`, `VectorAdamW`, `UpdateLoop` | `parts/training/adamw.py` |
| The learning rate: warmup, then a linear fall to 0.1 | `parts/training/Schedule` | `parts/training/schedule.py` |
| The settings and the run log (`run.json`) | `parts/training/TrainingSettings`, `RunLog` | `parts/training/settings.py`, `run_log.py` |
| Weights with names, saving and loading them | `parts/layers/Module`, `ModuleList`, `Parameter` | `parts/layers/layers.py` |
| Model folders and weight files | `support/storage/Checkpoint`, `SafetensorsFile`, `StoredTensor`, `math/numbers/*` | `support/checkpoint.py`, `weights.py`, `math/bfloat16.py` |
| Data files (`.jsonl`) | `support/storage/JsonlFile` | `support/data.py` |
| The kind of model (dense only), saved as `arch.json` | `parts/kinds/ModelKind`, `ModelKinds`, `dense/Dense` | `parts/kinds/kind.py`, `dense/model.py` |
| Python's shuffle, JSON and number formats in Java, so both versions give the same batches and files | `math/random/PythonRandom`, `SeededRandom`, `text/Json`, `PythonFloat`, `PythonFormat`, `PythonText` | (Python itself) |

## Build and test

Run every command from the top folder of the repo.

```bash
# Java: needs Java 17 and Maven. Runs the tests, then builds tiny-train/java/target/smalljson.jar
mvn -q -f tiny-train/java/pom.xml package
tiny-train/java/smalljson.sh --help

# Python: needs Python 3.10 or later and NumPy
pip install -r tiny-train/python/dependencies.txt pytest
(cd tiny-train/python && python3 -m pytest -q)
```

Neither build uses the other folders of the repo. The tests and the commands below read three things from the
repo: the tokenizer file `tests/fixtures/smollm2_tokenizer.json` (2 MB; `new-model` copies it into the model
folder), the 16 examples in [`sample/train.jsonl`](sample/train.jsonl) (the first rows of the repo's default
`data/train.jsonl`), and the training data.

The tests, the same four in each language: a new tiny model trains (the loss starts near 10.80 and falls over 6
steps); `new-model` gives the same weights for the same seed (in Python: the same file as the full version, byte
for byte); wrong command lines are refused; and the gradients from `backward()` match the slope of the loss,
measured by moving one weight of every table a little up and down.

## Make the data

This folder has no data maker: training reads `.jsonl` files, one example per line. Make them with the repo's
`make_data.py` (or the full Java version's `make-data` job, which writes the same bytes):

```bash
python3 make_data.py data                      # the default files; the two test files are needed for --avoid
python3 make_data.py data_big --train 50000 --train-only --seed 7 \
    --avoid data/test_same.jsonl data/test_new.jsonl gemini/gemini_test.jsonl
```

That writes `data_big/train.jsonl`, 50,000 examples, none of them a test message. The second training file,
`gemini/gemini_train.jsonl` (400 examples), is already in the repo.

## Train the tiny model

The same run in either language: 3,000 steps of 32 examples, peak learning rate 0.001 after 100 warmup steps, then
a linear fall to 0.1 of it, AdamW (0.9, 0.95, no weight decay), gradients clipped to length 1, seed 0. `--minutes`
is only a limit: the run stops early if the next step would end after it.

```bash
# Java
tiny-train/java/smalljson.sh new-model --size tiny --seed 0 --out base_tiny
tiny-train/java/smalljson.sh train --model base_tiny --data data_big --extra gemini/gemini_train.jsonl \
    --lr 0.001 --warmup 100 --batch 32 --steps 3000 --schedule steps --minutes 600 --threads 8 --seed 0 \
    --out tiny_dense

# Python
python3 tiny-train/python/new_model.py --size tiny --seed 0 --out base_tiny
python3 tiny-train/python/train.py --model base_tiny --data data_big --extra gemini/gemini_train.jsonl \
    --lr 0.001 --warmup 100 --batch 32 --steps 3000 --schedule steps --minutes 600 --threads 8 --seed 0 \
    --out tiny_dense
```

To time a few steps without saving anything, add `--speedtest 8` to the train command.

The result is a model folder (`config.json`, `model.safetensors`, `tokenizer.json`, `arch.json`) with the run
record `run.json`: the loss, time, token count and learning rate of every step. A Java run says
`"implementation": "java"` there. A model folder made by one language loads in the other.

## Expected numbers

- **The start.** A new model gives every token about the same chance, so the first loss is near ln 49,152 = 10.80.
  The run above starts at 10.7574.
- **The Python run** (the full version, 8 ARM cores): loss 10.7574 at step 1, 10.4943 at step 10, 0.4425 at step
  200; 3,000 steps took 95 minutes (1.9 s a step).
- **The first 8 steps**, from the same starting weights and the same data: 10.7574, 10.7500, 10.7203, 10.6860,
  10.6539, 10.6171, 10.5814, 10.5519. All four programs print exactly these: the Python and Java trainers here, and
  the two full versions. They are also the first 8 losses of the recorded Python run.
- **Pruned against full.** After 6 real steps, the pruned trainer saves the same weight file as the full version,
  byte for byte, in each language. So nothing that training uses was lost in the pruning.
- **Java against Python.** The batches are the same (Java has Python's shuffle), and the losses agree to the 4
  digits printed. The weights are not the same bits: after 6 steps the largest difference in any weight was
  0.0000016. Java adds numbers in another order than NumPy's math library, and over a long run such differences
  grow, so a Java run is a new sample of the same experiment, not a copy of the Python run.
- **`new-model` in the two languages.** For the same seed, Java and Python draw different random weights (each uses
  its own generator; the spread is the same). To repeat the recorded Python run's losses in Java, start the Java
  trainer from a folder made by the Python `new_model.py`.
- **Speed.** Only one measurement was made for this folder, on a server that was busy with another job, with 2
  threads and both programs running side by side: Java 4.7 to 5.0 s a step, Python 7.7 to 7.8 s a step (steps of 32
  examples, about 2,570 tokens). These are not the speeds of a free machine with 8 threads: measure yours with
  `--speedtest`.
