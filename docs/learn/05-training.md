# Lesson 5: Training

**You will learn:** what happens in one training step, what the loss measures, how the learning rate changes
during a run, and how training stays under a time limit.
**Code:** start with the training page, [`smalljson/core/training.py`](../../smalljson/core/training.py); its parts
are in [`smalljson/parts/training/`](../../smalljson/parts/training/) (AdamW, the schedules, the batches). The
gradients are in [`smalljson/math/tensor.py`](../../smalljson/math/tensor.py) and
[`smalljson/parts/layers/functions.py`](../../smalljson/parts/layers/functions.py)

## One training step

```mermaid
flowchart TB
    B["8 examples:<br>message + right answer"] --> T["token numbers and labels:<br>answer tokens are scored,<br>prompt tokens are not"]
    T --> M["model: numbers for every position;<br>scores for the next token only where<br>an answer token comes next"]
    M --> L["loss: how surprised the model was<br>by each right answer token, on average"]
    L --> G["backward pass: for every weight,<br>how the loss changes when that weight changes<br>(the gradient)"]
    G --> C["clip: if the gradients are too big<br>overall, shrink them"]
    C --> U["AdamW: move every weight a little the other way,<br>so the loss falls; the learning rate sets how far"]
    U -->|next step| B
```

## Only the answer is scored

Each example is the prompt followed by the right answer. At every position, the model predicts the next
token, but only the predictions inside the answer count. So the model learns to write answers, not to repeat
messages.

The labels sit under the tokens. Under each answer token, the label is that token's own number. Under the
prompt and the padding, it is -100 (`NOT_SCORED`): no token has that number, and `loss` (in `core/training.py`) leaves those
places out before it works out the loss.
Then each position is trained to predict the label one place to its right, because a position predicts the
next token: the last token of the prompt predicts the first token of the answer. Here is where the prompt
ends and the answer starts, in the example of "Try it" below:

| Position | 42 | 43 | 44 | 45 |
|---|---|---|---|---|
| token | `istant` | newline | `{"` | `action` |
| its own label | -100 | -100 | 39428 (`{"`) | 4667 (`action`) |
| what it is trained to predict: the label one place to the right | -100 (nothing) | 39428 (`{"`) | 4667 (`action`) | 25535 (`":"`) |

In the code this shift is one line of `loss`: `hidden[:, :-1]` (every position but the last) is
paired with `labels[:, 1:]` (every label but the first). Position i predicts token i + 1, so the last position
is left out (no token comes after it), and so is the first label (no position comes before it).

Training sees the whole example at once: prompt and answer go through the model in one pass, and every
position predicts its next token at the same time. That is allowed because each position only looks back
([lesson 4](04-the-model.md)), so it never sees the token it must predict. Writing an answer cannot work that
way: each new token depends on the one before it, so it goes one token at a time, with the key/value cache.

"The other way" in the diagram: if making a weight bigger would make the loss bigger (a positive gradient),
AdamW makes that weight a little smaller, and the other way round. So the loss goes down.

## The loss

For each answer token, the model gives some probability to the right token. The loss of that token is
minus the natural logarithm of that probability (`ln`, base e; `math.log` in Python). This is called
"cross-entropy". The step's loss is the average over the answer tokens:

| Probability of the right token | Loss |
|---|---|
| 1.0 (sure and right) | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |

Why minus the logarithm, and not something simpler such as 1 − probability? Because it punishes a sure but
wrong guess hard. Going from 0.1 down to 0.01 adds 2.30 to the loss, just as much as going from 1.0 down to
0.1. With 1 − probability, 0.1 and 0.01 would cost almost the same (0.9 and 0.99).

One step, with small numbers. The model gives 3 possible tokens a score each, and token 0 is the right one:

```python
>>> import math
>>> import numpy as np
>>> from smalljson.math import Tensor
>>> from smalljson.parts.layers import functions as F
>>> scores = Tensor([2.0, 1.0, 0.1], requires_grad=True)   # the model's scores for tokens 0, 1 and 2
>>> [round(p, 2) for p in F.softmax(scores).data.tolist()]   # softmax turns them into probabilities
[0.66, 0.24, 0.1]
>>> loss = F.cross_entropy(scores.reshape(1, 3), np.array([0]))   # 1 position; the right token is token 0
>>> round(loss.item(), 2), round(-math.log(F.softmax(scores).data[0]), 2)   # = minus ln of 0.66
(0.42, 0.42)
>>> loss.backward()   # the gradient: how the loss changes when each score changes
>>> [round(g, 2) for g in scores.grad.tolist()]   # right token: its probability minus 1; the others: theirs
[-0.34, 0.24, 0.1]
>>> scores.data -= 1.0 * scores.grad   # one step against the gradient, with a learning rate of 1.0
>>> [round(s, 2) for s in scores.data.tolist()], round(F.cross_entropy(scores.reshape(1, 3), np.array([0])).item(), 2)
([2.34, 0.76, 0.0], 0.26)
```

The right token's gradient is negative (-0.34): raising its score would lower the loss. So the step against
the gradient raised it. The wrong tokens' gradients are positive, so their scores went down. The loss fell
from 0.42 to 0.26. Training does the same for all 135 million weights at once, with a much smaller learning
rate.

Where does "probability minus 1" come from? For softmax followed by this loss, the calculus works out to a
simple rule: each score's gradient is its probability, minus 1 for the right token. With many scored
positions, each gradient is also divided by their number, because the loss is their average.

## How the gradients are worked out

A gradient is wanted for a tensor made with `requires_grad=True`, such as a weight (a `Parameter`), and for
everything worked out from it. Writing answers needs no gradients, so it runs inside `with no_grad():`, where
tensors remember nothing: that saves memory and time.

`loss.backward()` above found the gradient of each score. Libraries such as PyTorch do this for you; in this
project, [`smalljson/parts/layers/`](../../smalljson/parts/layers/) does it, in two parts:

1. Every operation (add, multiply, matrix multiply, softmax, ...) makes a new `Tensor`. When a gradient is
   wanted, the new tensor also remembers its inputs and a small function, `pass_back`. Given the gradient of the new tensor, `pass_back` returns the gradient of
   each input. That is the chain rule from calculus, written out once for each operation. In plain words: if
   a small change to an input changes the result 3 times as much, and a small change to the result changes
   the loss 2 times as much, then a small change to the input changes the loss 3 × 2 = 6 times as much, like
   two gears in a row.
2. `backward()` starts at the loss and visits every tensor that led to it, in reverse order, back to the
   weights. A tensor used twice gets the sum of both gradients.

A small case: y = a × b + a, with a = 3 and b = 4. If a grows by a tiny amount, y grows by b + 1 = 5 times that
amount (once through a × b, once through + a). If b grows, y grows by a = 3 times that amount:

```python
>>> a, b = Tensor(3.0, requires_grad=True), Tensor(4.0, requires_grad=True)
>>> y = a * b + a
>>> y.backward()
>>> a.grad.item(), b.grad.item()
(5.0, 3.0)
```

The backward pass of that example, drawn. Each arrow carries a gradient back from the loss's end, `y`; `a` is
used twice, so its two gradients add up:

```mermaid
flowchart RL
    Y["y = a × b + a = 15<br>its gradient: 1"] -->|"1"| P["a × b = 12<br>its gradient: 1"]
    Y -->|"1"| A["a = 3<br>gradient: 4 + 1 = 5"]
    P -->|"1 × b = 4"| A
    P -->|"1 × a = 3"| B["b = 4<br>gradient: 3"]
```

Only `a` and `b` keep their gradient, in `.grad`. A tensor in between, such as `a × b`, passes its gradient on
and keeps none, as in PyTorch.

How do we know each `pass_back` formula is right? By measuring. Nudge one input a tiny bit up and down, and see
how much the loss changes per unit of nudge. That must equal the gradient. Here for the 3 scores of the
example above:

```python
>>> start, nudge = np.array([2.0, 1.0, 0.1]), 1e-6   # 64-bit numbers, for a precise check
>>> def loss_at(values):
...     return F.cross_entropy(Tensor(values.reshape(1, 3)), np.array([0])).item()
>>> measured = []
>>> for i in range(3):   # nudge score i up and down: how much does the loss change per unit?
...     up, down = start.copy(), start.copy()
...     up[i] += nudge
...     down[i] -= nudge
...     measured.append(round((loss_at(up) - loss_at(down)) / (2 * nudge), 2))
>>> measured   # the same as the gradient that backward() worked out
[-0.34, 0.24, 0.1]
```

The tests run this check on every operation of the engine ([`tests/test_engine.py`](../../tests/test_engine.py)),
and they compare whole training steps with the numbers PyTorch gave for the same model
([`tests/fixtures/torch_reference/`](../../tests/fixtures/torch_reference/)).

### The gradients of a weight table

The weights of a model get their gradients the same way. Here is the weight table from lesson 4, scoring two
tokens. Its scores favour token 0, but the right token is token 1:

```python
>>> from smalljson.parts.layers import Linear
>>> table = Linear(3, 2)
>>> table.weight.data[...] = [[1.0, 0.0, 2.0], [0.5, 0.5, 0.0]]
>>> scores = table(Tensor([[1.0, 2.0, 3.0]]))   # scores 7 and 1.5
>>> loss = F.cross_entropy(scores, np.array([1]))   # the right token is token 1
>>> round(loss.item(), 2)
5.5
>>> loss.backward()
>>> table.weight.grad.round(2)   # row 0 (token 0's weights) should go down, row 1 up
array([[ 1.  ,  1.99,  2.99],
       [-1.  , -1.99, -2.99]], dtype=float32)
>>> F.cross_entropy(table(Tensor([[1.0, 2.0, 3.0]])), np.array([1])).backward()   # again, without clearing
>>> table.weight.grad.round(2)   # twice as big: backward() adds to the gradient already there
array([[ 1.99,  3.98,  5.98],
       [-1.99, -3.98, -5.98]], dtype=float32)
```

That is why each training step starts by clearing the old gradients (`zero_grad` in `step`, on the training page).

The dense model in comparison 2 started at a loss of 1.9316<!--dense_c2/loss@1--> and ended at
0.0001<!--dense_c2/loss@139-->.

## The learning rate

The learning rate sets how far each step moves the weights. This project uses a peak of 0.0002 with the
AdamW optimizer, and changes the rate during the run:

- **Warm-up.** The rate rises over the first 5 steps. Big early steps could shake up what the pretrained
  model already knows.
- **Then it falls to 10% of the peak.** Big steps early, small careful steps at the end.
- **Two ways to plan the fall.** `--schedule steps` reaches 10% at the last planned step.
  `--schedule time` reaches 10% when the time limit is up; comparison 2 used it to give every kind of
  model the same minutes.

The charts below are drawn from the numbers in `runs/`, by `make_results.py`. The loss falls fast in the
first steps, then slowly. The gated looped model and the mixture of experts take more time per step, so
within the same 8.5-minute limit they take fewer steps.

<!-- charts:start -->
```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f6feb"}}}}%%
xychart-beta
    title "dense (dense_c2): answer loss at each step"
    x-axis "training step" 1 --> 139
    y-axis "loss" 0 --> 2
    line [1.9316, 1.4477, 0.8548, 0.2685, 0.1115, 0.3207, 0.2157, 0.124, 0.1062, 0.0689, 0.0619, 0.0728, 0.1068, 0.0619, 0.0779, 0.0586, 0.0553, 0.0328, 0.1215, 0.062, 0.0555, 0.0462, 0.0249, 0.0338, 0.0288, 0.024, 0.0247, 0.0208, 0.0407, 0.0147, 0.018, 0.0319, 0.0257, 0.0175, 0.026, 0.0354, 0.0549, 0.0576, 0.0094, 0.0493, 0.0025, 0.0131, 0.0187, 0.0052, 0.0163, 0.0085, 0.0085, 0.0101, 0.0039, 0.0017, 0.0192, 0.0013, 0.009, 0.0232, 0.0041, 0.0026, 0.0008, 0.0005, 0.0208, 0.0038, 0.0054, 0.0046, 0.0058, 0.0328, 0.0063, 0.0078, 0.0143, 0.0176, 0.0022, 0.0092, 0.002, 0.004, 0.004, 0.0206, 0.0215, 0.0098, 0.0055, 0.0004, 0.0021, 0.0078, 0.0017, 0.0007, 0.002, 0.0045, 0.0012, 0.0102, 0.0027, 0.0003, 0.0015, 0.0003, 0.0009, 0.0011, 0.0077, 0.0117, 0.0004, 0.0004, 0.0087, 0.0108, 0.0236, 0.0061, 0.0023, 0.0314, 0.0005, 0.0001, 0.0068, 0.0026, 0.0003, 0.015, 0.0173, 0.0053, 0.0015, 0.0007, 0.0045, 0.0004, 0.0003, 0.0025, 0.0031, 0.0001, 0.0008, 0.0002, 0.0001, 0.0002, 0.0113, 0.0011, 0.0001, 0.0199, 0.0001, 0.0002, 0.0001, 0.0014, 0.0065, 0.0001, 0.0001, 0.0043, 0.004, 0.0001, 0.0003, 0.0001, 0.0001]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f6feb"}}}}%%
xychart-beta
    title "gated looped (loop_v2): answer loss at each step"
    x-axis "training step" 1 --> 89
    y-axis "loss" 0 --> 2
    line [1.9316, 1.4477, 0.8549, 0.2685, 0.1114, 0.3209, 0.2135, 0.1209, 0.1054, 0.0674, 0.0617, 0.0711, 0.1065, 0.0623, 0.076, 0.0581, 0.054, 0.0323, 0.12, 0.061, 0.0546, 0.0449, 0.0227, 0.033, 0.0308, 0.024, 0.0246, 0.0209, 0.0405, 0.0155, 0.0192, 0.0321, 0.0261, 0.0191, 0.0289, 0.0371, 0.057, 0.058, 0.0106, 0.0264, 0.0041, 0.0113, 0.0198, 0.0032, 0.0131, 0.0109, 0.0062, 0.0106, 0.0036, 0.0015, 0.0159, 0.0008, 0.0064, 0.0105, 0.0005, 0.0023, 0.0007, 0.0021, 0.0243, 0.0007, 0.0022, 0.005, 0.0022, 0.0011, 0.0064, 0.0104, 0.0129, 0.0153, 0.0013, 0.001, 0.0022, 0.0003, 0.0011, 0.0147, 0.0076, 0.007, 0.0041, 0.0055, 0.0004, 0.0046, 0.0005, 0.0003, 0.0191, 0.0016, 0.0006, 0.0025, 0.0009, 0.0008, 0.001]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f6feb"}}}}%%
xychart-beta
    title "mixture of experts (moe_c2): answer loss at each step"
    x-axis "training step" 1 --> 97
    y-axis "loss" 0 --> 2
    line [1.9316, 1.4215, 0.8131, 0.2551, 0.1111, 0.3131, 0.1905, 0.3335, 0.1148, 0.0797, 0.0719, 0.0788, 0.1129, 0.0601, 0.0825, 0.0702, 0.0763, 0.0566, 0.1084, 0.0558, 0.0645, 0.0583, 0.0258, 0.0478, 0.0363, 0.028, 0.0313, 0.0247, 0.037, 0.0143, 0.0231, 0.0284, 0.0281, 0.0194, 0.0346, 0.0608, 0.0485, 0.0458, 0.0082, 0.0106, 0.0208, 0.0068, 0.0156, 0.0033, 0.0048, 0.0097, 0.0178, 0.0137, 0.007, 0.0012, 0.0027, 0.0016, 0.0092, 0.0099, 0.0032, 0.001, 0.0027, 0.0686, 0.0331, 0.0067, 0.0048, 0.0093, 0.005, 0.0043, 0.0077, 0.0115, 0.0132, 0.0227, 0.0028, 0.001, 0.0008, 0.0013, 0.0008, 0.0203, 0.0229, 0.0157, 0.0102, 0.0017, 0.0015, 0.0094, 0.0021, 0.0011, 0.004, 0.0041, 0.0032, 0.0046, 0.0029, 0.0014, 0.005, 0.0012, 0.0017, 0.0027, 0.0177, 0.0057, 0.0015, 0.0006, 0.0232]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f6feb"}}}}%%
xychart-beta
    title "dense (dense_c2): learning rate as a share of its peak"
    x-axis "training step" 1 --> 139
    y-axis "share of peak" 0 --> 1
    line [0.2, 0.4, 0.6, 0.8, 1, 0.966, 0.961, 0.956, 0.951, 0.946, 0.94, 0.933, 0.92, 0.906, 0.901, 0.895, 0.89, 0.885, 0.879, 0.874, 0.869, 0.863, 0.857, 0.852, 0.847, 0.842, 0.837, 0.831, 0.825, 0.811, 0.797, 0.792, 0.787, 0.781, 0.776, 0.771, 0.765, 0.76, 0.756, 0.75, 0.745, 0.74, 0.735, 0.73, 0.724, 0.717, 0.704, 0.69, 0.685, 0.68, 0.675, 0.67, 0.665, 0.659, 0.654, 0.647, 0.642, 0.636, 0.631, 0.625, 0.62, 0.613, 0.603, 0.589, 0.58, 0.576, 0.571, 0.566, 0.56, 0.555, 0.549, 0.544, 0.539, 0.534, 0.529, 0.524, 0.518, 0.512, 0.505, 0.494, 0.481, 0.473, 0.468, 0.463, 0.457, 0.452, 0.447, 0.442, 0.437, 0.43, 0.425, 0.419, 0.413, 0.407, 0.402, 0.396, 0.384, 0.37, 0.362, 0.357, 0.352, 0.347, 0.341, 0.336, 0.33, 0.325, 0.32, 0.315, 0.309, 0.303, 0.297, 0.292, 0.283, 0.269, 0.258, 0.252, 0.246, 0.241, 0.235, 0.23, 0.225, 0.218, 0.213, 0.208, 0.203, 0.197, 0.192, 0.186, 0.181, 0.17, 0.156, 0.147, 0.14, 0.135, 0.129, 0.124, 0.118, 0.113, 0.108]
```
<!-- charts:end -->

In the last chart, the rate drops from 1 to 0.966 right after warm-up, not to just under 1. That is because
`--schedule time` lets the rate fall with the clock, not with the step count, and the 5 warm-up steps had
already used about 4% of the 8.5 minutes. The small bends come from steps that took longer than others.

## Staying under the time limit

Before each step, the trainer checks its own clock. If the time so far plus the length of the last step
would pass `--minutes`, it stops. So a run ends over the limit only if its last step was slower than the
step before, and only by the difference. (Before the first step there is no earlier step to go by, so a
limit shorter than one step can be passed by almost a whole step.)

## Settings used in this project

| Setting | Value | Why |
|---|---|---|
| batch | 8 examples | small enough for a CPU step of a few seconds |
| peak learning rate | 0.0002 | a common size for fine-tuning a small model |
| AdamW betas | 0.9, 0.95 | AdamW keeps two running averages for each weight. Each step, the first keeps 90% of its old value and adds 10% of the new gradient, so the steps go in a steadier direction. The second does the same with the squared gradient (95% old, 5% new); a square is big whenever the gradient swings far, either way, and the square root brings it back to the gradient's own size. Each weight moves by the first average divided by the square root of the second, so a weight whose gradient jumps around a lot takes smaller steps |
| weight decay | 0 | short runs, so no need to pull weights toward zero |
| gradient clipping | 1.0 | all the gradients together count as one long list of numbers. If its length (the square root of the sum of their squares) is above 1.0, every gradient is scaled down by the same factor, so the length becomes 1.0 and the direction stays. So one odd batch cannot move the weights too far |
| numbers | 32-bit | the training server has no fast 16-bit math for training |

## Try it

Look at the labels of one example: which tokens are scored?

```python
>>> from smalljson.core.training import encode, fine_tune
>>> from smalljson.parts.training import NOT_SCORED
>>> from smalljson.support.checkpoint import read_tokenizer
>>> from smalljson.support.data import DatasetBuilder
>>> tokenizer = read_tokenizer("tests/fixtures/smollm2_tokenizer.json")
>>> example = DatasetBuilder(1).make_files(train=1, train_only=True)["train"][0]
>>> example.message
'Hello team. Is it possible to send over 3 pallets to Victoria Dock on Fri at 09:45? Thank you.'
>>> ids, labels, real = encode([example], tokenizer)
>>> scored = labels[0] != NOT_SCORED
>>> int((~scored).sum()), int(scored.sum())   # tokens in the prompt, tokens in the answer
(44, 38)
>>> tokenizer.decode(labels[0][scored].tolist())
'{"action":"delivery","item":"pallet","quantity":3,"day":"Friday","time":"09:45","place":"Victoria Dock","urgent":false}<|im_end|>'
>>> for position in range(41, 47):   # where the prompt ends and the answer starts
...     token = repr(tokenizer.decode([ids[0, position].item()]))
...     print(position, token, labels[0, position].item(), "-> predicts", labels[0, position + 1].item())
41 'ass' -100 -> predicts -100
42 'istant' -100 -> predicts -100
43 '\n' -100 -> predicts 39428
44 '{"' 39428 -> predicts 4667
45 'action' 4667 -> predicts 25535
46 '":"' 25535 -> predicts 31625
```

Read line 43: the newline is part of the prompt, so its own label is -100. But its numbers must predict
39428, which is `{"`, the first token of the answer. Lines 41 and 42 predict -100: what comes after them is
still prompt, so nothing is scored there.

The learning rate of a 60-step run, as a share of the peak:

```python
>>> from smalljson.parts.training import StepSchedule
>>> schedule = StepSchedule(planned=60, warmup=5)
>>> [round(schedule.scale(step, elapsed=0), 2) for step in (0, 1, 2, 3, 4, 5, 30, 59)]
[0.2, 0.4, 0.6, 0.8, 1.0, 0.98, 0.57, 0.1]
```

Train a tiny random model for a few steps and watch its loss fall:

```python
>>> from smalljson.parts.kinds import Dense
>>> from smalljson.parts.model import LanguageModel, ModelConfig
>>> from smalljson.parts.layers import manual_seed
>>> from smalljson.parts.training import TrainingSettings
>>> manual_seed(0)   # the same random starting weights every time
>>> model = LanguageModel(ModelConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
...                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8))
>>> examples = DatasetBuilder(1).make_files(train=24, train_only=True)["train"]
>>> settings = TrainingSettings(steps=6, batch=4, lr=0.003, warmup=1)
>>> run = fine_tune(model, Dense(), tokenizer, examples, settings)   # doctest: +ELLIPSIS
step    1  loss ...
>>> run["log"][0]["loss"] > run["log"][-1]["loss"]
True
```

## Check yourself

1. Why is the loss of the prompt tokens not counted?
   <details><summary>Answer</summary>

   The model would then also learn to predict the customers' messages, which is not its job, and the
   training time would be split between two goals.
   </details>
2. A run's loss is 0.0001. Does that mean the model will get every test message right?
   <details><summary>Answer</summary>

   No. The loss is measured on training examples. A model can learn its training data almost perfectly
   and still fail on new wording; that is what the test files are for.
   </details>

Next: [Lesson 6, testing](06-testing.md)
