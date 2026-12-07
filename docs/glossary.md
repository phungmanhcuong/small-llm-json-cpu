# Glossary

Plain meanings of the words used in this project, in alphabetical order. The lesson where each one matters
most is in brackets.

| Word | Meaning |
|---|---|
| **AdamW** | The optimizer used here. It moves each weight by an amount that adapts to how that weight's gradient has behaved over recent steps. [5] |
| **attention** | The part of a layer where tokens share information: each token mixes the values of itself and the earlier tokens, weighted by how well its query matches their keys. [4] |
| **backward pass** | The computation that finds, for every weight, the gradient of the loss: `loss.backward()`, in `smalljson/math/tensor.py`. [5] |
| **batch** | The group of examples used in one training step (8 here), or of messages answered at once in testing (32 here). [5, 6] |
| **bfloat16** | A 16-bit number format. The release stores weights in it to halve the download; they are turned back into 32-bit numbers when loaded. |
| **BPE (byte pair encoding)** | The tokenizer's method: start with single bytes, then join neighbouring pairs in the order of a learned merge list. [3] |
| **cache (key/value)** | The saved keys and values of earlier tokens, so that each new token of an answer needs only one short step. [4] |
| **causal** | A token may look only at itself and at earlier tokens, never later ones. [4] |
| **checkpoint** | A saved model folder: settings, weights, tokenizer, and which kind of model it is. |
| **cross-entropy** | The loss used here: minus the logarithm of the probability the model gave to the right token. [5] |
| **dense model** | The plain model: every layer used once, every weight used for every token. [7] |
| **embedding** | The table that turns each token number into a list of numbers (576 here). [4] |
| **epoch** | One pass over all the training examples. Runs here are shorter than one epoch of the 3,400 examples. |
| **expert** | In a mixture of experts, one of several copies of the feed-forward part. [7] |
| **feed-forward part** | The part of a layer that works on each token alone: widen, gate, narrow. [4] |
| **fine-tuning** | Training an already trained model a little more, on examples of one job. [1] |
| **fixture** | A file that tests compare against, recorded once from a trusted source. See `tests/fixtures/`. |
| **gate** | A number that sets how much of something passes through. In the looped model, one learned number per extra pass sets how much that pass counts; it starts at 0 [7]. In SwiGLU, one widened list dims the other, number by number [4]. |
| **gradient** | For each weight, the direction and size of the change that would make the loss grow fastest. Training moves the other way. [5] |
| **gradient check** | Testing a gradient formula by measuring: nudge one input a tiny bit up and down, and see how much the result changes per unit of nudge. The two must agree. [5] |
| **greedy decoding** | Writing an answer by always taking the token with the highest score. No randomness. [6] |
| **head** | One of the copies of attention that run side by side (9 query heads here). [4] |
| **hidden state** | The list of numbers that stands for one token inside the model (576 here). [4] |
| **label** | The right token at a position (the position before it is trained to predict it, because each position predicts the next token), or "not scored": -100, a number no token has (token numbers start at 0). [5] |
| **layer** | One block of the model: attention, then the feed-forward part (30 layers here). [4] |
| **learning rate** | How far each training step moves the weights. [5] |
| **load-balancing loss** | An extra loss that keeps a mixture of experts from sending most tokens to the same few experts (here, with 2 experts per token, the same two). [7] |
| **logits** | Another word for the scores the model gives to every possible next token. [4] |
| **looped model** | A model that runs some of its layers more than once. [7] |
| **loss** | One number that says how wrong the model's predictions were. Training makes it smaller. [5] |
| **mask** | A table of yes/no values that says which tokens may look at which. It hides padding and later tokens. [6] |
| **merge list** | The ordered list of token pairs that BPE joins. [3] |
| **mixture of experts (MoE)** | A model where a router sends each token to only some of several expert copies. [7] |
| **NumPy** | The one library this project uses. It holds numbers in arrays and does math on whole arrays at once, such as multiplying two tables. |
| **optimizer** | The rule that turns gradients into weight changes (AdamW here). [5] |
| **overfitting, memorising** | Learning the training examples so closely that new examples go wrong, such as copying a training place name instead of the message's. [8] |
| **padding** | Filler tokens that make the texts in a batch the same length. They are masked or never seen. [5, 6] |
| **pretrained model** | A model already trained on a lot of text by someone else (SmolLM2-135M-Instruct here). [1] |
| **prompt** | The text the model reads before it writes: here the chat format around the message. [1, 6] |
| **query, key, value** | The three lists of numbers each token makes in attention: what it looks for, what it offers, what it passes on. [4] |
| **residual connection** | Adding a part's output to its input instead of replacing it (the "+" in the layer diagram). [4] |
| **RMSNorm** | Rescales a token's numbers so that their root mean square is 1, then multiplies them by learned weights. [4] |
| **RoPE (rotary positions)** | Turns queries and keys by angles that grow with position, so attention can tell how far apart tokens are. [4] |
| **router** | In a mixture of experts, the small layer that scores the experts for each token. [7] |
| **safetensors** | A simple file format for weights: the header's length (8 bytes), the header (JSON: each tensor's name, number type, shape and place in the file), then all the raw bytes. `smalljson/support/weights.py` reads and writes it. |
| **seed** | The starting number of a random generator. The same seed gives the same "random" choices every time. [2] |
| **SHA-256** | A fingerprint of a file's bytes. If one byte changes, the fingerprint changes. Used to check downloads and data files. [2] |
| **softmax** | Turns a list of scores into weights or probabilities that are positive and add up to 1. [4] |
| **special token** | A token with a job in the chat format, such as `<|im_end|>`, which ends a turn. [3] |
| **step** | One update of the weights: one batch, one loss, one backward pass, one optimizer move. [5] |
| **SwiGLU** | The design of the feed-forward part: one widened copy gates another (with the SiLU function), then the result is narrowed. [4] |
| **tensor** | A table of numbers with any number of dimensions. In this project a `Tensor` also remembers how it was made, so that gradients can flow back through it. [5] |
| **tied weights** | The output layer reuses the embedding table instead of having its own. [4] |
| **token** | A small piece of text (a word, part of a word, or a byte) with its own number. [3] |
| **tokenizer** | The code that turns text into token numbers and back. [3] |
| **upcycling** | Turning a trained dense model into a mixture of experts by copying its feed-forward parts. [7] |
| **warm-up** | The first steps of training, where the learning rate rises from small to its peak. [5] |
| **weight** | One learned number of the model. SmolLM2-135M has about 135 million. [4] |
