# Code tour

Where each idea lives, and how the parts fit together. The Python version (`smalljson/`) and the Java version
(`java/`) have the same layout, so this tour fits both.

**Start with two pages.** Together they show every key idea of a language model, and how the ideas connect:

| Page | What it shows | Python | Java |
|---|---|---|---|
| The model | how a language model computes: tokens, the embedding, the layers (attention, then feed-forward), the scores, and writing one token at a time | [`core/model.py`](../smalljson/core/model.py) | [`core/Model.java`](../java/llm/src/main/java/smalljson/core/Model.java) |
| Training | how it learns: the loop, one step, the loss, an example as tokens; then testing: answers and scoring | [`core/training.py`](../smalljson/core/training.py) | [`core/Training.java`](../java/llm/src/main/java/smalljson/core/Training.java) |

Everything else is a detail of one step on those pages, one level down.

## The levels

| Level | Folder | What |
|---|---|---|
| 1. core | `smalljson/core/` | the two pages |
| 2. parts | `smalljson/parts/` | one file per idea; they compute, and never read or write files |
| 3. support | `smalljson/support/`, and the scripts at the top of the repo | files, the download, making the data, the jobs |
| numbers | `smalljson/math/` | tensors that remember how they were made |

A test keeps the levels honest ([`tests/test_levels.py`](../tests/test_levels.py), and `LevelsTest` in Java): the
core and the parts never use support or files; the parts never use the core; inside the parts, the kinds may use
the model and the model may use the layers, never the other way round.

## The key ideas, one file each

| Idea | What it does | Python (`smalljson/parts/`) | Java (`smalljson.parts`) | Lesson |
|---|---|---|---|---|
| Task | the 7 fields of an answer; one example | [`data/task.py`](../smalljson/parts/data/task.py) | `data.Task`, `Answer`, `Example` | [1](learn/01-the-job.md) |
| Prompt | what the model reads and what it must write | [`data/prompt.py`](../smalljson/parts/data/prompt.py) | `data.PromptFormat` | [5](learn/05-training.md) |
| Tokenizer | text to token numbers and back | [`tokenizer/tokenizer.py`](../smalljson/parts/tokenizer/tokenizer.py) | `tokenizer.ByteLevelBpeTokenizer` | [3](learn/03-tokens.md) |
| Embedding, Linear | weight tables; `Module` finds every weight of a model by name | [`layers/layers.py`](../smalljson/parts/layers/layers.py) | `layers.Embedding`, `Linear`, `Module` | [4](learn/04-the-model.md) |
| The math | each operation, with its gradient formula: `attention`, `softmax`, `cross_entropy`, ... | [`layers/functions.py`](../smalljson/parts/layers/functions.py) | `layers.Functions` | [4](learn/04-the-model.md), [5](learn/05-training.md) |
| Attention | a token takes in what the tokens before it hold | [`model/attention.py`](../smalljson/parts/model/attention.py) | `model.Attention` | [4](learn/04-the-model.md) |
| Rotary positions | tell attention where each token stands | [`model/rotary_embedding.py`](../smalljson/parts/model/rotary_embedding.py) | `model.RotaryEmbedding` | [4](learn/04-the-model.md) |
| Feed-forward | works on each token alone | [`model/feed_forward.py`](../smalljson/parts/model/feed_forward.py) | `model.FeedForward` | [4](learn/04-the-model.md) |
| RMSNorm | keeps each token's numbers near 1 in size | [`model/rms_norm.py`](../smalljson/parts/model/rms_norm.py) | `model.RMSNorm` | [4](learn/04-the-model.md) |
| Block | the weights of one layer: attention, feed-forward, two norms | [`model/block.py`](../smalljson/parts/model/block.py) | `model.Block` | [4](learn/04-the-model.md) |
| Backbone | the embedding, the layers in order, the final norm; the steps of a run | [`model/backbone.py`](../smalljson/parts/model/backbone.py) | `model.Backbone`, `LayerStep` | [4](learn/04-the-model.md) |
| LanguageModel | the whole model's weights; which weights to train | [`model/language_model.py`](../smalljson/parts/model/language_model.py) | `model.LanguageModel` | [4](learn/04-the-model.md) |
| Model sizes | the sizes that a `config.json` holds (support reads the file) | [`model/config.py`](../smalljson/parts/model/config.py) | `model.ModelConfig` | [4](learn/04-the-model.md) |
| Key/value cache | what attention worked out for the tokens already read | [`model/kv_cache.py`](../smalljson/parts/model/kv_cache.py) | `model.KVCache` | [4](learn/04-the-model.md) |
| Left padding | prompts of different lengths as one block, for writing | [`model/left_padded_batch.py`](../smalljson/parts/model/left_padded_batch.py) | `model.LeftPaddedBatch` | [4](learn/04-the-model.md) |
| The kinds | dense (the model as it comes); looped (the top half of the layers runs again, through gates); MoE (experts and a router in every second layer) | [`kinds/`](../smalljson/parts/kinds/) | `kinds.dense`, `kinds.looped`, `kinds.moe` | [7](learn/07-model-kinds.md) |
| Batch | one training batch: tokens, labels, which tokens are real | [`training/batch.py`](../smalljson/parts/training/batch.py) | `training.Batch` | [5](learn/05-training.md) |
| Batcher | which examples go together in each step | [`training/batcher.py`](../smalljson/parts/training/batcher.py) | `training.Batcher` | [5](learn/05-training.md) |
| Schedule | the learning rate rises, then falls | [`training/schedule.py`](../smalljson/parts/training/schedule.py) | `training.Schedule` | [5](learn/05-training.md) |
| AdamW | moves the weights after each step; gradient clipping | [`training/adamw.py`](../smalljson/parts/training/adamw.py) | `training.AdamW` | [5](learn/05-training.md) |
| Settings, run log | every number that steers a run; what a run records | [`training/settings.py`](../smalljson/parts/training/settings.py), [`run_log.py`](../smalljson/parts/training/run_log.py) | `training.TrainingSettings`, `RunLog` | [5](learn/05-training.md) |
| Strict scoring | an answer counts only if the whole JSON matches | [`evaluation/scorer.py`](../smalljson/parts/evaluation/scorer.py) | `evaluation.StrictScorer` | [6](learn/06-testing.md) |
| Tensor | numbers that remember how they were made, so `backward()` can find every gradient | [`math/tensor.py`](../smalljson/math/tensor.py) | module `math`: `Tensor` | [5](learn/05-training.md) |

**Java only: small classes in place of loose arrays.** Python passes NumPy arrays around. The Java version wraps
its arrays in small classes that know their own layout: `math.Matrix` and `math.Shape`, and in `parts.values` the
token numbers (`TokenIds`), the positions (`Positions`), the attention masks (`CausalMask`, `PaddedMask`) and the
rotary angles (`Angles`). [Lesson 10](learn/10-oop-in-java.md) explains them, and the ideas of object-oriented
programming with them.

A good reading order: the two pages; then attention, feed-forward and the rest of `parts/model/`; then
`parts/training/`; then the kinds. Read `parts/layers/functions.py` and `math/tensor.py` when you want to see how
the math and the gradients work: they do what a library such as PyTorch would do, on NumPy alone.

## Support: files and jobs

| File (`smalljson/support/`) | Classes | Job | Lesson |
|---|---|---|---|
| [`phrasing.py`](../smalljson/support/phrasing.py) | `Phrasebook` | every way a message may say a number, a time, a day or an action | [2](learn/02-the-data.md) |
| [`data.py`](../smalljson/support/data.py) | `AnswerSampler`, `MessageWriter`, `DatasetBuilder`, `JsonlFile` | the practice data: answer first, then the message | [2](learn/02-the-data.md) |
| [`gemini.py`](../smalljson/support/gemini.py) | `GeminiPromptBuilder`, `MessageChecker`, `GeminiReplies` | Gemini's messages, checked by code | [2](learn/02-the-data.md) |
| [`weights.py`](../smalljson/support/weights.py) | `SafetensorsFile` | reading and writing weight files | [4](learn/04-the-model.md) |
| [`hub.py`](../smalljson/support/hub.py) | `ModelFiles` | downloading the base model, with fingerprint checks | [4](learn/04-the-model.md) |
| [`checkpoint.py`](../smalljson/support/checkpoint.py) | `Checkpoint` | saving and loading a model folder of any kind; reading `config.json` and `tokenizer.json` | [7](learn/07-model-kinds.md) |
| [`evaluating.py`](../smalljson/support/evaluating.py) | `test_file`, `rescore` | a test file in, the answers and the scores out | [6](learn/06-testing.md) |
| [`results.py`](../smalljson/support/results.py) | `RunRecord`, `ResultsTable`, `TrainingCharts` | the README table and the training charts, built from `runs/` | [8](learn/08-experiments.md) |

The scripts at the top of the repo (`train.py`, `evaluate.py`, ...) only read their command-line options and call
the pages and the support files.

## How the model's classes fit together

The classes hold the weights. The model page runs them.

```mermaid
classDiagram
    class LanguageModel {
        +ModelConfig config
        +Backbone model
        +lm_head
        +weights_to_train(top_layers)
    }
    class Backbone {
        +embed_tokens
        +layers
        +norm
        +rotary
        +build(config)
        +steps()
    }
    class LoopedBackbone {
        +extra_passes
        +steps()
    }
    class Block {
        +input_layernorm
        +self_attn
        +post_attention_layernorm
        +mlp
    }
    class ModelKind {
        +apply(model)
        +convert(model, seed)
        +training_pass(model, real)
    }
    LanguageModel *-- Backbone
    Backbone "1" *-- "30" Block : layers
    Backbone *-- RotaryEmbedding
    Block *-- Attention
    Block *-- FeedForward
    Block "1" *-- "2" RMSNorm
    Attention ..> KVCache : keeps keys and values in, one entry per layer pass
    ModelKind <|-- Dense
    ModelKind <|-- Looped
    ModelKind <|-- MixtureOfExperts
    Backbone <|-- LoopedBackbone
    Looped ..> LoopedBackbone : puts in place of the Backbone
    LoopedBackbone "1" *-- "15" GatedPass : extra_passes
    MixtureOfExperts ..> ExpertFeedForward : puts in place of 15 mlp parts
    ExpertFeedForward "1" *-- "4" FeedForward : experts
```

- A solid line with a filled diamond means "is made of": a `Block` is made of attention, a feed-forward
  part and two norms.
- A line with a hollow triangle means "is a kind of": `Looped` is a kind of `ModelKind`.
- A dotted arrow means "uses" or "changes".

The model page ([`core/model.py`](../smalljson/core/model.py)) has four functions that use these classes:

| Function | What it does |
|---|---|
| `hidden_states(model, ids)` | the embedding, then every step of `Backbone.steps()` (one block each), then the final norm |
| `block(layer, x, ...)` | one layer: attention, then feed-forward, each added to the running numbers |
| `scores(model, hidden)` | the output layer: a score for each token that could come next |
| `write(model, prompts, ...)` | writing: take the best-scoring token, add it, run again, with the cache |

Every class in the drawing that holds weights is a `Module` ([`parts/layers/layers.py`](../smalljson/parts/layers/layers.py));
the kinds (`ModelKind` and the three below it) and `KVCache` hold none, so they are plain classes. A `Module`
finds its weights by looking through its own attributes. `model.state_dict()` gives a dictionary from each
weight's name to its numbers. The name is the path to the weight, for example
`model.layers.0.self_attn.q_proj.weight`, where `0` is a place in the list of layers (the first layer): the same
names as in Hugging Face's weight files.
`convert(model, seed)` is `apply(model)` after setting the random seed, so the MoE router starts the same way
in every run.

A kind changes a loaded dense model in place. `Looped.apply` swaps `model.model` for a `LoopedBackbone` that
takes over the same layers and adds 15 gated steps, and `MixtureOfExperts.apply` swaps 15 `mlp` parts for
`ExpertFeedForward` parts made of copies of them. So the pretrained weights are kept, not built again at random.

## How `train.py` uses the pages

```mermaid
sequenceDiagram
    participant S as train.py
    participant C as Checkpoint
    participant T as core/training.py
    participant M as core/model.py
    participant K as ModelKind
    S->>C: load the base model (downloaded once by ModelFiles)
    C-->>S: LanguageModel and tokenizer
    S->>K: convert(model, seed): turn the dense model into the kind
    S->>T: fine_tune(model, kind, tokenizer, examples, settings)
    loop every step, until the planned steps are done or the time is up
        T->>T: Batcher picks 8 examples; encode: tokens and labels
        T->>T: step begins: set the learning rate, clear the old gradients
        T->>K: training_pass(model, real): MoE learns which tokens are real
        T->>M: hidden_states(model, ids)
        M-->>T: the last layer's numbers
        K-->>T: the kind's extra loss (0 unless MoE)
        T->>M: scores, only where an answer token comes next
        T->>T: the answer loss (plus MoE's small extra loss), backward pass, clip, AdamW step
    end
    T-->>S: the run record: loss, time and learning rate of every step
    S->>C: save(model, kind) into the --out folder
```

One training step, with the shapes of the numbers. The 8 examples are padded to the longest one, about 90
tokens; each answer has about 38 tokens, so about 300 positions are scored:

```mermaid
flowchart LR
    T["8 examples<br>as text"] --> I["token numbers<br>(8, 90)"]
    I --> H["hidden states<br>(8, 90, 576)"]
    H --> S["scores, only where an<br>answer token comes next<br>(about 300, 49,152)"]
    S --> L["the loss:<br>one number"]
    L --> G["a gradient for<br>each weight<br>being trained"]
    G --> A["AdamW moves<br>those weights"]
```

## How `evaluate.py` uses the pages

```mermaid
flowchart LR
    C["Checkpoint.load"] --> E["support/evaluating.py:<br>test_file"]
    F["JsonlFile:<br>test messages"] --> E
    E --> P["PromptFormat:<br>build each prompt"]
    P --> A["core/training.py: answers<br>(tokenizer: encode; then 32 prompts at a time)"]
    A --> G["core/model.py: write"]
    G --> D["tokenizer: decode"]
    D --> S["score<br>(StrictScorer)"]
    S --> O["predictions_*.jsonl<br>and summary.json"]
```

## The tests

`python3 -m pytest` runs them all in a few seconds, with no download.

| Test file | What it proves |
|---|---|
| [`test_data.py`](../tests/test_data.py) | the data files have the same bytes as always; answers are right; test messages never reach training |
| [`test_gemini.py`](../tests/test_gemini.py) | the checker keeps right messages, drops each kind of wrong fact, and gives the recorded verdict on all 1,200 cases |
| [`test_tokenizer.py`](../tests/test_tokenizer.py) | the same token numbers as Hugging Face's tokenizers on tricky texts, full prompts and all 4,000 messages |
| [`test_engine.py`](../tests/test_engine.py) | every operation's gradient equals the measured change (64-bit numbers); AdamW, clipping, and 16-bit rounding as PyTorch does them |
| [`test_weights.py`](../tests/test_weights.py) | weight files follow the safetensors format; downloads are checked byte by byte |
| [`test_model.py`](../tests/test_model.py) | the same scores and answers as Hugging Face's own model code; the three kinds; saving and loading |
| [`test_training.py`](../tests/test_training.py) | only the answer is scored; padding changes nothing; the schedules; a short run learns; a training step gives the losses, gradients and weights that PyTorch gave |
| [`test_levels.py`](../tests/test_levels.py) | the levels hold: the core and the parts never use support or files; the parts never use the core |
| [`test_evaluation.py`](../tests/test_evaluation.py) | the strict rule; the saved answers give the published scores again |
| [`test_docs.py`](../tests/test_docs.py) | every link works, every number matches its source, and every `>>>` example in the docs runs |
| [`test_results.py`](../tests/test_results.py) | the README table and the training charts match `runs/` |

## The Java version

[`java/`](../java/) holds the same project in Java 17, with no libraries, in the same layout: the two pages
([`Model.java`](../java/llm/src/main/java/smalljson/core/Model.java) and [`Training.java`](../java/llm/src/main/java/smalljson/core/Training.java)), the parts
(`smalljson.parts`: data, tokenizer, layers, model, kinds, training, evaluation), then the jobs and files around
them (`smalljson.support`). The number work and the text handling are separate modules, `math` and `text`. Each
script is a job of one Java command. The [Java guide](../java/README.md) says how each part was checked against
what the Python version made.
