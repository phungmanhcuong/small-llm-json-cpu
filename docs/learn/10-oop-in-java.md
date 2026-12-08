# Lesson 10: Object-oriented programming again, with this code (Java)

**You will learn:** the main ideas of object-oriented programming (OOP), each shown on a real class of the Java
version: what a class is for, private fields, interfaces, inheritance, and objects that never change.
**Code:** [`java/math/`](../../java/math/src/main/java/smalljson/math/) (`Matrix`, `Shape`, `Tensor`) and
[`parts/values/`](../../java/llm/src/main/java/smalljson/parts/values/) (token numbers, positions, masks, angles).
The Java guide is [`java/README.md`](../../java/README.md).

This lesson is about the Java version only. You do not need it for lessons 1 to 9.

## 1. A class keeps data and its operations together

A matrix is a table of numbers with rows and columns. Before, the Java code kept a matrix as three loose things:
an array and two sizes. Every call had to pass all of them, in the right order:

```java
// before: which of m, k and n is which? The compiler cannot tell you.
float[] c = MatMul.multiply(a, b, m, k, n);
float[] t = MatMul.transpose(c, m, n);
```

Now a [`Matrix`](../../java/math/src/main/java/smalljson/math/Matrix.java) holds the array and its sizes together,
and the operations belong to it:

```java
Matrix c = a.times(b);          // A . B
Matrix t = c.transpose();
Matrix d = a.plus(b).scaled(0.5f);
```

Java does not let you define operators for your own classes: you cannot make `a * b` work for two matrices. So
the operators are methods with plain names: `times`, `plus`, `minus`, `scaled`, `transpose`.

What the class gives you:

- **Fewer mistakes.** `a.times(b)` checks that `a`'s columns match `b`'s rows. With loose arrays, a wrong size
  gave wrong numbers, or an error far from the cause.
- **Code that reads like the math.** In [`Functions.linear`](../../java/llm/src/main/java/smalljson/parts/layers/Functions.java)
  the line is `w.times(all.transpose()).transpose()`, and the comment above it says the same thing.
- **One place to look.** How a matrix is laid out in memory (row after row) is the business of `Matrix` and the
  two products behind it, and of nobody else.

There are two ways to make a matrix, and the names say which is which. `new Matrix(array, rows, columns)` uses your
array as it is: a view, with no copy. `Matrix.copyOf(array, from, rows, columns)` copies a piece of a longer array.
A method like `copyOf` that makes an object is called a static factory. In Java a constructor always has the
class's own name (`Matrix`). A static factory is a method called on the class itself, so it can have a name that
says what it does.

One thing to know: a `Matrix` is plain numbers. It does not remember how it was made, so no gradient flows through
it. Only a [`Tensor`](../../java/math/src/main/java/smalljson/math/Tensor.java) does that (lesson 5). The model's
operations use `Matrix` inside, for the multiplying, and return a `Tensor`.

## 2. Encapsulation: private fields, and rules checked once

"Encapsulation" means: a class hides its data and lets others use it only through methods. The point is not the
hiding. The point is that the class can then **promise** something about its data, because nobody else can break
the promise.

[`Shape`](../../java/math/src/main/java/smalljson/math/Shape.java) holds the sizes of a tensor, for example
(8, 12, 576). Its promise: the sizes never change, and none is below 0.

```java
Shape shape = Shape.of(8, 12, 576);
shape.count();          // 55,296 numbers
shape.with(-1, 49152);  // a NEW shape (8, 12, 49152): -1 means the last axis; `shape` itself stays as it was
```

To keep the promise, `Shape.of` copies the array it is given, and `sizes()` hands out a copy. If it kept your
array, you could change the shape later by changing your array.

[`ModelConfig`](../../java/llm/src/main/java/smalljson/parts/model/ModelConfig.java) is the second example.
Before, its fields were public and anyone could change them at any time:

```java
// before
ModelConfig config = new ModelConfig();
config.hiddenSize = 32;
config.headDim = 7;      // an odd number: wrong, but nothing says so until the model runs
```

Now the settings are given by name to a builder, and `build()` checks them all at once:

```java
ModelConfig config = ModelConfig.builder().hiddenSize(32).numAttentionHeads(4).numKeyValueHeads(2).headDim(8).build();
ModelConfig.builder().headDim(7).build();   // refused here: "head_dim must be even"
```

After `build()`, a config never changes. So every part of the model that reads it sees the same sizes.

**An honest limit.** A private field does not always protect the data. `Tensor.data()` returns the tensor's own
array of numbers, not a copy, and whoever has the array can change the numbers in it:

```java
float[] numbers = tensor.data();   // the tensor's own array
numbers[0] = 99f;                  // this changes the tensor
```

Copying the array for every reader would cost more than the model's math, so `Tensor` does not copy. What the
private field does protect: nobody can swap the whole array for another one, and a gradient set by hand
(`setGrad`) must have the right size. The rule for the rest is written in the comment: read the numbers; only an
optimizer writes to them. When you read "private" in someone's code, ask what it really protects.

## 3. Interfaces and polymorphism: one call, several behaviours

An interface says what can be asked of an object, not how the object does it. "Polymorphism" means: the caller
writes one call, and the object it happens to have decides what runs.

The model runs its layers step by step. Most steps are plain: the layer's result goes on. The looped kind
(lesson 7) adds gated steps: a learned number, the gate, decides how much of the layer's change to keep. Before,
one class did both, with an `if`:

```java
// before
public Tensor gated(Tensor before, Tensor after) {
    if (gate == null) {
        return after;
    }
    return before.add(gate.mul(after.sub(before)));
}
```

Now [`LayerStep`](../../java/llm/src/main/java/smalljson/parts/model/LayerStep.java) is an interface with two
small classes, and each one knows only its own case. They are written as records. A `record` is Java's short way
to write a small class that only holds values: `record Plain(int layer, int cacheEntry)` gives you two private
final fields, a constructor, the methods `layer()` and `cacheEntry()`, and `equals`, `hashCode` and `toString`.

```java
public interface LayerStep {
    int layer();        // which layer runs
    int cacheEntry();   // where it keeps its keys and values
    Tensor result(Tensor before, Tensor after);

    record Plain(int layer, int cacheEntry) implements LayerStep {
        public Tensor result(Tensor before, Tensor after) {
            return after;
        }
    }

    record Gated(int layer, int cacheEntry, Parameter gate) implements LayerStep {
        public Tensor result(Tensor before, Tensor after) {
            return before.add(gate.mul(after.sub(before)));
        }
    }
}
```

The model page (the class [`Model`](../../java/llm/src/main/java/smalljson/core/Model.java)) asks every step the
same question and does not know which kind it has:

```java
x = step.result(x, block(...));
```

The same idea appears in other places of the code:

| Interface or parent | Its kinds | Who calls it without knowing which kind |
|---|---|---|
| `Schedule` | `Steps`, `Time` | the training loop asks which share of the full learning rate to use (a number up to 1) |
| `LayerStep` | `Plain`, `Gated` | the model page asks for a step's result |
| `AttentionMask` | `CausalMask`, `PaddedMask` | attention asks where a token may look |
| `ModelKind` | `Dense`, `Looped`, `MixtureOfExperts` | training asks the kind for its extra loss |
| `MatrixProduct` | `MatMul` (plain loops), `VectorMatMul` (vector loops) | `Matrix.times` |

**When is an `if` better?** Two classes and an interface are more to read than one `if`. Polymorphism pays when
the same question is asked in several places, or when a third kind may come. For a choice made in one place,
between two cases that will stay two, an `if` is fine. The gated step is a close call; it is here because the
looped kind is a real second case with its own data (the gate).

**Keep method calls out of the innermost loop.** Attention works out a score for every pair of tokens. If it
asked the mask "may this one look at that one?" (`mask.allows(...)`) inside that loop, there would be a method
call for every pair, in every layer. So attention calls `mask.rows(...)` once: the mask answers the question for
every pair, into plain arrays of flags, and the loop then reads the arrays. Polymorphism picks what to do; the hot
loop does it on plain arrays.

## 4. Inheritance, and when not to use it

With inheritance, a class takes over the fields and methods of a parent and adds or changes some. Use it when
the child truly **is a** kind of the parent and the two share real behaviour.

The biggest family in this code is [`Module`](../../java/llm/src/main/java/smalljson/parts/layers/Module.java).
Every part of the model that holds weights is a `Module`: `Linear`, `Embedding`, `Attention`, `Block`, the whole
`LanguageModel`. The parent does the work they all need: finding every weight by name, switching between training
and testing, loading saved weights. A child only says which parts and weights it has.

A small new family is [`IntGrid`](../../java/llm/src/main/java/smalljson/parts/values/IntGrid.java), a table of
whole numbers with rows of equal width. Its children are `TokenIds` (which token stands where) and `Positions`
(where each token stands in its text). The parent copies the rows, checks them, and reads a cell; each child
adds what only it needs (`TokenIds.column`, `Positions.next`).

Why two classes for the same layout? So that the compiler can tell them apart. The embedding takes `TokenIds`
and the rotary positions take `Positions`. Passing one for the other no longer compiles; with two `int[][]`
arrays, it did, and gave wrong numbers. Note that no method takes "an `IntGrid`": that would let either child in,
and lose this check.

A parent can also fix the order of work and leave one step to its children. `AttentionMask` is an abstract
class. Two of its methods are `abstract`, so each kind of mask must write its own: `answer(...)` says whether one
query may look at one key, and `ownRows()` says for how many rows of a batch the mask has answers of its own (0
when every row gets the same answers).
Its methods `allows(...)` and `rows(...)` are `final`: no child can change them. `allows` checks the places it is
asked about, then calls `answer`. `rows` calls `answer` for every pair and checks the result the same way for
every kind: no token may be left with nothing to look at. This is all of `CausalMask` that matters:

```java
public final class CausalMask extends AttentionMask {
    @Override
    protected boolean answer(int row, int query, int key, int queries, int keys) {
        return key <= query + keys - queries;  // the queries are the last of the keys
    }

    @Override
    protected int ownRows() {
        return 0;  // the same for every row of a batch
    }
}
```

**Interface or abstract class?** Use an interface when the kinds only share what can be asked of them
(`LayerStep`, `Schedule`). Use an abstract class when the parent also holds shared code or fields, such as the
checks in `AttentionMask.rows` or the copying in `IntGrid`. A record can implement an interface, but it cannot
extend a class.

**When not to inherit:**

- **No parent for a single child.** There is one optimizer, `AdamW`, and no `Optimizer` parent above it. A
  parent written for one child is a guess about children that do not exist yet. Add it when the second one comes.
- **Prefer "has a" to "is a"** when a class only wants to use another's work. A `Block` has an `Attention` and a
  `FeedForward`; it is not a kind of either. This is called composition. `LoopedBackbone` (the looped kind's
  model body) shows both. It extends `Backbone`, so it *is a* backbone and the model page can run it like any
  other. And it holds the dense backbone's own layer objects, which it *has*, so the layers keep their weights.
- **Do not inherit to save typing.** Sharing three lines is not a reason. `IntGrid` is near that line; it is
  worth it here for the checks that both children must make the same way.

## 5. Objects that never change

A `Shape`, a `TokenIds`, a `Positions`, a `PaddedMask` and a built `ModelConfig` never change after they are
made. Their fields are `final`, and the arrays they are given, they copy. Such objects are easy to reason about: you can
hand one to any method and know it comes back the same.

Three things in Java that look like "never changes" but are not:

- **`final` on an array field fixes the field, not the array.** `private final int[] sizes` can never point to
  another array, but code that holds the array can still write `sizes[0] = 5`. That is why `Shape` copies arrays
  in and out.
- **A `record` with an array inside compares the arrays by identity**, not by their numbers. Two records that
  hold two separate arrays with the same numbers are not `equals`. So `Angles`, which holds two arrays, is a normal class with its own `equals`.
  `LayerStep.Plain`, with two whole numbers, is a record.
- **A view shares its array.** A `Matrix` is not in the list above. Its own operations never change it; they
  return a new matrix. But `tensor.asMatrix(rows, columns)` gives a `Matrix` on the tensor's own numbers, with no
  copy, because copying 28 million numbers for every multiplication would be slow. So if the tensor's numbers
  change, the matrix sees the new numbers.

**Equal objects.** By default, two Java objects are `equals` only when they are the very same object. A class
whose objects stand for values says otherwise: two `Shape` objects with the same sizes are equal. Such a class
writes its own `equals`, and with it `hashCode`, because Java expects equal objects to give the same hash code.
`Matrix`, `Shape`, `IntGrid`, `Angles` and the masks all do this.

## 6. Did the program change?

No. Every change in this lesson kept the arithmetic and its order. The check: the old program and the new one
train the same model for 3 steps and save the weights; the two files are the same, bit for bit, for all three
kinds of model. The speed per training step was measured before and after, too: no slower
([`java/README.md`](../../java/README.md#speed) has the numbers).

## Check yourself

1. Why does `Shape.of(sizes)` copy the array it is given?
2. `Tensor.data()` is a method on a private field. What does that protect, and what does it not protect?
3. The model page calls `step.result(x, ...)`. How does it know whether the step is gated?
4. Why is there no `Optimizer` parent class above `AdamW`?
5. Why is `Angles` a class and `LayerStep.Plain` a record?

<details><summary>Answers</summary>

1. So that nobody can change the shape later by changing their own array. The shape promises never to change.
2. It protects the field: nobody can replace the array, and `setGrad` checks the size. It does not protect the
   numbers in the array: whoever holds the array can change them.
3. It does not know, and does not need to. The step object decides: a `Plain` step returns the layer's result, a
   `Gated` step mixes it with the numbers before.
4. There is only one optimizer. A parent for one child guesses at children that do not exist.
5. `Angles` holds arrays, and a record would compare them by identity. `Plain` holds two whole numbers, which a
   record compares by value.

</details>

## Try it

All in the Java version. Run the tests with `mvn -f java/pom.xml test` after each change.

1. **A new operation.** Add `Matrix.negated()`, which returns a new matrix with every number times -1. Write a
   test for it in `MatrixTest` first. Does `negated()` change the matrix it is called on? It must not.
2. **A third schedule.** Add `Schedule.Constant`, whose share is always 1. Which lines of the training loop
   must change to use it? (Look at `Training.fineTune`: only the line that picks the schedule.)
3. **A third mask.** Add `WindowMask`: a token sees itself and only the 4 tokens before it. Which class do you
   extend, and which methods must you write? What does the parent check for you? Careful: there can be more keys
   than queries (the cache). The queries are then the last of the keys: with 5 keys and 2 queries, query 0 is
   key 3 and query 1 is key 4 (`keys - queries + query`). `CausalMask` above uses the same sum.
4. **Break a promise, and watch a test catch it.** In `Shape.of`, remove `.clone()`. Which test in `ShapeTest`
   fails, and what does its message tell you?

Back to the start: [Lesson 1](01-the-job.md) · Words you may not know: [glossary](../glossary.md) · Where
everything is in the code: [code tour](../code-tour.md)
