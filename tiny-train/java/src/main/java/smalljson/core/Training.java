package smalljson.core;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

import smalljson.math.Tensor;
import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.parts.training.AdamW;
import smalljson.parts.training.Batch;
import smalljson.parts.training.Batcher;
import smalljson.parts.training.RunLog;
import smalljson.parts.training.Schedule;
import smalljson.parts.training.TrainingSettings;
import smalljson.text.PythonFloat;

/**
 * How a language model learns a task, on one page; {@link Model} shows how the model computes. Each line names
 * where the details are.
 *
 * <pre>
 * TRAINING: a model learns from examples (fineTune; step, again and again). A new model with random weights and
 * a pretrained one train the same way.
 *   example      a message and its JSON answer                             parts.data.Example
 *   batch        the prompt's tokens, then the answer's; only the          encode(), parts.tokenizer, Batcher
 *                answer's tokens are scored
 *   numbers      the model reads the batch (token embeddings, 30 layers,   Model.hiddenStates
 *                a final norm): 576 numbers for every token
 *   scores       the output layer turns them into a score for each of     Model.scores; only where a token
 *                the 49,152 possible next tokens                           is scored, to save work
 *   loss         how wrong those scores were, on the answer's tokens       loss()
 *   gradients    loss.backward(): for every weight being trained, which    math.Tensor
 *                way the loss goes up
 *   new weights  AdamW moves each weight being trained a little the        step(), parts.training.AdamW,
 *                other way, by this step's learning rate (it rises,        Schedule
 *                then falls)
 * TESTING (writing answers and scoring them) is in the full version: java/, Training.answers and Training.score.
 * Loading and saving models, files and the command line: smalljson.support, the jobs that call this page.
 * The sizes here (30 layers, 576 numbers, 49,152 tokens) are SmolLM2-135M's; the code reads them from the model.
 * The tiny model has 4 layers and 96 numbers per token.
 * </pre>
 */
public final class Training {
    private static final PromptFormat FORMAT = new PromptFormat();

    private Training() {
    }

    /**
     * Training (the full version fine-tunes a pretrained model with it, hence the name): step after step until the
     * planned steps are done or the time is up, and the run record (the loss,
     * time and learning rate of every step). speedtest 0 trains for real; speedtest N times N real steps.
     */
    public static Map<String, Object> fineTune(LanguageModel model, ModelKind kind, ByteLevelBpeTokenizer tokenizer,
                                               List<Example> examples, TrainingSettings settings, int speedtest) {
        settings.check(speedtest);  // settings that make sense, or an error that says which one does not
        AdamW optimizer = optimizer(model.weightsToTrain(), settings.lr);  // every weight
        Iterator<List<Example>> batches = new Batcher(examples, settings.batch, new PythonRandom(settings.seed))
            .iterator();  // a new random order every round
        int planned = speedtest > 0 ? speedtest : settings.plannedSteps();
        double limit = settings.minutes * 60;  // seconds
        Schedule schedule = settings.schedule.equals("time") && speedtest == 0
            ? new Schedule.Time(limit, settings.warmup)  // the learning rate falls with the clock ...
            : new Schedule.Steps(planned, settings.warmup);  // ... or with the steps
        model.train(true);
        long started = System.nanoTime();
        RunLog log = new RunLog(started, speedtest > 0 ? "speed test done" : "planned steps done");
        double stepSeconds = 0;
        try {
            for (int step = 0; step < planned; step++) {
                double elapsed = (System.nanoTime() - started) / 1e9;
                // Stop before a step that would end past the time limit, judging by how long the last one took.
                if (speedtest == 0 && elapsed + stepSeconds > limit) {
                    log.stoppedBy("time limit: the next step would end after " + PythonFloat.repr(settings.minutes)
                                  + " minutes");
                    break;
                }
                double lr = settings.lr * schedule.scale(step, elapsed);
                long begin = System.nanoTime();
                Batch batch = encode(batches.next(), tokenizer);
                float loss = step(model, optimizer, batch, lr);
                stepSeconds = (System.nanoTime() - begin) / 1e9;
                log.step(step, loss, stepSeconds, batch.tokens(), lr);
            }
        } finally {  // test mode again, even after an error
            model.eval();
        }
        return log.record(model, kind, settings, planned, examples.size());
    }

    /**
     * AdamW as this project uses it: its two running averages keep 0.9 (of the gradient) and 0.95 (of its square) of
     * their old value at each step. Each step subtracts lr * m / (sqrt(v) + 1e-8) from a weight, where m and v
     * are the two averages, each corrected for the first few steps. So no step is much bigger than lr, and a
     * weight whose gradient keeps flipping sign hardly moves (m stays near 0). No weight decay.
     */
    public static AdamW optimizer(List<Parameter> weights, double lr) {
        return new AdamW(weights, lr, 0.9, 0.95, 1e-8, 0.0);
    }

    /** One training step, the heart of it all. Returns the answer loss, for the run log. */
    public static float step(LanguageModel model, AdamW optimizer, Batch batch, double lr) {
        model.train(true);  // training mode (again, so that step() alone is safe)
        optimizer.setLr(lr);
        optimizer.zeroGrad();  // forget the last step's gradients
        Tensor loss = loss(model, batch);
        // backward() follows every operation back from the loss, so every weight being trained gets its gradient.
        loss.backward();
        AdamW.clipGradNorm(optimizer.weights(), 1.0);  // all gradients together longer than 1: shrink them to 1
        optimizer.step();  // every weight being trained moves a little, against its gradient
        return loss.item();
    }

    /**
     * The loss of one batch. Training needs no writing loop: the model reads the whole row once and guesses the next
     * token at every place at the same time; it cannot peek, because a token never looks ahead (Model.hiddenStates).
     * The model's output at place t is its guess for the token at t + 1, and only the
     * answer's tokens count. The output layer runs only where a token is scored, which saves 49,152 scores for
     * every prompt or padding token.
     */
    public static Tensor loss(LanguageModel model, Batch batch) {
        Tensor hidden = Model.hiddenStates(model, batch.ids());  // (rows, length, 576): the last layer's numbers
        int rows = batch.ids().rows();
        int length = batch.ids().width();
        List<Integer> scored = new ArrayList<>();
        List<Integer> targets = new ArrayList<>();
        for (int b = 0; b < rows; b++) {
            for (int t = 0; t + 1 < length; t++) {  // place t guesses token t + 1
                if (batch.labels()[b][t + 1] != Batch.NOT_SCORED) {  // NOT_SCORED: prompt or padding
                    scored.add(b * length + t);  // the place, counted across all rows
                    targets.add(batch.labels()[b][t + 1]);
                }
            }
        }
        Tensor picked = hidden.reshape(rows * length, hidden.dim(2)).rows(ints(scored));  // (scored places, 576)
        return Functions.crossEntropy(Model.scores(model, picked), ints(targets));
    }

    /**
     * Examples as one training batch: each row is the prompt's tokens, then the answer's tokens. Only the answer's
     * tokens are scored: the model learns to write answers, not to repeat requests. Short rows are padded on the
     * right, after the text, where no real token looks at them.
     */
    public static Batch encode(List<Example> examples, ByteLevelBpeTokenizer tokenizer) {
        List<int[]> rows = new ArrayList<>();
        List<Integer> answerStarts = new ArrayList<>();
        for (Example example : examples) {
            List<Integer> tokens = new ArrayList<>(tokenizer.encode(FORMAT.prompt(example.message())));
            answerStarts.add(tokens.size());  // the answer starts here: the tokens before it are not scored
            tokens.addAll(tokenizer.encode(FORMAT.target(example.answer())));
            rows.add(ints(tokens));
        }
        return Batch.pad(rows, answerStarts, tokenizer.tokenId(PromptFormat.END));  // the end token pads
    }

    private static int[] ints(List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }
}
