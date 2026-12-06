# Code tour

Where each idea lives, and how the parts fit together. All the logic is in the `smalljson/` package, one class
per job. The scripts at the top of the repo only read their command-line options and call the package.

## The package, file by file

| File | Classes | Job | Lesson |
|---|---|---|---|
| [`task.py`](../smalljson/task.py) | `Answer`, `Example` | what the job is: the 7 fields | [1](learn/01-the-job.md) |
| [`phrasing.py`](../smalljson/phrasing.py) | `Phrasebook` | every way a message may say a number, a time, a day or an action | [2](learn/02-the-data.md) |
| [`data.py`](../smalljson/data.py) | `AnswerSampler`, `MessageWriter`, `DatasetBuilder`, `JsonlFile` | the practice data: answer first, then the message | [2](learn/02-the-data.md) |
| [`gemini.py`](../smalljson/gemini.py) | `GeminiPromptBuilder`, `MessageChecker`, `GeminiReplies` | Gemini's messages, checked by code | [2](learn/02-the-data.md) |
| [`tokenizer.py`](../smalljson/tokenizer.py) | `ByteAlphabet`, `PieceSplitter`, `ByteLevelBPETokenizer` | text to token numbers and back | [3](learn/03-tokens.md) |
| [`model.py`](../smalljson/model.py) | `ModelConfig`, `RMSNorm`, `RotaryEmbedding`, `KVCache`, `Attention`, `FeedForward`, `Block`, `Backbone`, `LeftPaddedBatch`, `LanguageModel` | the transformer, and writing answers | [4](learn/04-the-model.md) |
| [`weights.py`](../smalljson/weights.py) | `SafetensorsFile` | reading and writing weight files | [4](learn/04-the-model.md) |
| [`hub.py`](../smalljson/hub.py) | `ModelFiles` | downloading the base model, with fingerprint checks | [4](learn/04-the-model.md) |
| [`checkpoint.py`](../smalljson/checkpoint.py) | `Checkpoint` | saving and loading a model folder of any kind | [7](learn/07-model-kinds.md) |
| [`prompt.py`](../smalljson/prompt.py) | `PromptFormat` | what the model reads and what it must write | [5](learn/05-training.md) |
| [`training.py`](../smalljson/training.py) | `TrainingSettings`, `StepSchedule`, `TimeSchedule`, `Batcher`, `Trainer` | fine-tuning within a time limit | [5](learn/05-training.md) |
| [`evaluation.py`](../smalljson/evaluation.py) | `StrictScorer`, `Evaluator` | testing a model | [6](learn/06-testing.md) |
| [`kinds.py`](../smalljson/kinds.py) | `ModelKind`, `Dense`, `Looped`, `GatedPass`, `LoopedBackbone`, `MixtureOfExperts`, `ExpertFeedForward` | the three kinds of model | [7](learn/07-model-kinds.md) |
| [`results.py`](../smalljson/results.py) | `RunRecord`, `ResultsTable`, `TrainingCharts` | the README table and the training charts, built from `runs/` | [8](learn/08-experiments.md) |

A good reading order: `task.py`, `data.py`, `tokenizer.py`, `model.py`, `training.py`, `evaluation.py`,
`kinds.py`.

## How the model classes fit together

```mermaid
classDiagram
    class LanguageModel {
        +ModelConfig config
        +Backbone model
        +lm_head
        +forward(ids)
        +hidden_states(ids)
        +generate(prompts, end_id, pad_id)
    }
    class Backbone {
        +embed_tokens
        +layers
        +norm
        +rotary
        +build(config)
        +run_layers()
    }
    class LoopedBackbone {
        +extra_passes
        +run_layers()
    }
    class Block {
        +input_layernorm
        +self_attn
        +post_attention_layernorm
        +mlp
    }
    class ModelKind {
        +apply(model)
        +training_pass(model, ids, real)
    }
    LanguageModel *-- Backbone
    Backbone "1" *-- "30" Block : layers
    Backbone *-- RotaryEmbedding
    Block *-- Attention
    Block *-- FeedForward
    Block "1" *-- "2" RMSNorm
    Attention ..> KVCache : keeps keys and values in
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

A kind changes a loaded dense model in place. `Looped.apply` swaps `model.model` for a `LoopedBackbone` that
takes over the same layers, and `MixtureOfExperts.apply` swaps 15 `mlp` parts for `ExpertFeedForward` parts
made of copies of them. So the pretrained weights are kept, not built again at random.

## How `train.py` uses the classes

```mermaid
sequenceDiagram
    participant S as train.py
    participant C as Checkpoint
    participant T as Trainer
    participant K as ModelKind
    S->>C: load the base model (downloaded once by ModelFiles)
    C-->>S: LanguageModel and tokenizer
    S->>K: convert(model, seed): turn the dense model into the kind
    S->>T: Trainer(model, kind, tokenizer, settings)
    S->>T: train(examples)
    loop every step, until the planned steps are done or the time is up
        T->>T: Batcher: 8 examples as tokens and labels
        T->>T: train_step begins: set the learning rate, clear the old gradients
        T->>K: training_pass(model, ids, real)
        K-->>T: the last layer's numbers, and the kind's extra loss (0 unless MoE)
        T->>T: the answer loss, backward pass, clip, AdamW step
    end
    T-->>S: the run record: loss, time and learning rate of every step
    S->>C: save(model, kind) into the --out folder
```

## How `evaluate.py` uses the classes

```mermaid
flowchart LR
    C["Checkpoint.load"] --> E["Evaluator"]
    F["JsonlFile:<br>test messages"] --> E
    E --> P["PromptFormat:<br>build each prompt"]
    P --> K["ByteLevelBPETokenizer:<br>encode"]
    K --> G["LanguageModel.generate:<br>32 at a time"]
    G --> D["tokenizer: decode"]
    D --> S["StrictScorer: score"]
    S --> O["predictions_*.jsonl<br>and summary.json"]
```

## The tests

`python3 -m pytest` runs them all in a few seconds, with no download.

| Test file | What it proves |
|---|---|
| [`test_data.py`](../tests/test_data.py) | the data files have the same bytes as always; answers are right; test messages never reach training |
| [`test_gemini.py`](../tests/test_gemini.py) | the checker keeps right messages, drops each kind of wrong fact, and gives the recorded verdict on all 1,200 cases |
| [`test_tokenizer.py`](../tests/test_tokenizer.py) | the same token numbers as Hugging Face's tokenizers on tricky texts, full prompts and all 4,000 messages |
| [`test_weights.py`](../tests/test_weights.py) | weight files follow the safetensors format; downloads are checked byte by byte |
| [`test_model.py`](../tests/test_model.py) | the same scores and answers as Hugging Face's own model code; the three kinds; saving and loading |
| [`test_training.py`](../tests/test_training.py) | only the answer is scored; padding changes nothing; the schedules; a short run learns |
| [`test_evaluation.py`](../tests/test_evaluation.py) | the strict rule; the saved answers give the published scores again |
| [`test_docs.py`](../tests/test_docs.py) | every link works, every number matches its source, and every `>>>` example in the docs runs |
| [`test_results.py`](../tests/test_results.py) | the README table and the training charts match `runs/` |
