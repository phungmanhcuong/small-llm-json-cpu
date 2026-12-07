package smalljson.core;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

import smalljson.math.Tensor;
import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.evaluation.StrictScorer;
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
 * FINE-TUNING: a pretrained model learns from examples (fineTune; step, again and again)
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
 *   kinds        a kind changes the model once, when it is built; in       parts.kinds
 *                training, MoE also adds a small balance loss
 * TESTING: the model writes each answer one token at a time (answers; Model.write); an answer counts only if all 7
 * fields are exactly right (score, parts.evaluation.StrictScorer)
 * Loading and saving models, files and the command line: smalljson.support, the jobs that call this page.
 * The sizes here (30 layers, 576 numbers, 49,152 tokens) are SmolLM2-135M's; the code reads them from the model.
 * </pre>
 */
public final class Training {
    private static final PromptFormat FORMAT = new PromptFormat();

    private Training() {
    }

    /**
     * Fine-tuning: step after step until the planned steps are done or the time is up, and the run record (the loss,
     * time and learning rate of every step). speedtest 0 trains for real; speedtest N times N real steps.
     */
    public static Map<String, Object> fineTune(LanguageModel model, ModelKind kind, ByteLevelBpeTokenizer tokenizer,
                                               List<Example> examples, TrainingSettings settings, int speedtest) {
        settings.check(kind, speedtest);  // settings that make sense, or an error that says which one does not
        AdamW optimizer = optimizer(model.weightsToTrain(settings.trainLayers), settings.lr);  // all, or the top layers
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
                float loss = step(model, kind, optimizer, batch, lr, settings.balanceWeight);
                stepSeconds = (System.nanoTime() - begin) / 1e9;
                log.step(step, loss, stepSeconds, batch.tokens(), lr);
            }
        } finally {  // test mode again, even after an error: in training mode, MoE layers keep making balance losses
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
    public static float step(LanguageModel model, ModelKind kind, AdamW optimizer, Batch batch, double lr,
                             double balanceWeight) {
        model.train(true);  // training mode (again, so that step() alone is safe): MoE makes its balance loss
        optimizer.setLr(lr);
        optimizer.zeroGrad();  // forget the last step's gradients
        Losses losses = loss(model, kind, batch);
        // backward() follows every operation back from the loss, so every weight being trained gets its gradient.
        // MoE's balance loss counts a little (balanceWeight); the other kinds have none.
        losses.answer().add(losses.extra().mul((float) balanceWeight)).backward();
        AdamW.clipGradNorm(optimizer.weights(), 1.0);  // all gradients together longer than 1: shrink them to 1
        optimizer.step();  // every weight being trained moves a little, against its gradient
        return losses.answer().item();  // only the answer loss, so that the three kinds compare fairly
    }

    /** The answer loss, and the kind's extra loss (MoE's balance loss; 0 for the other kinds). */
    public record Losses(Tensor answer, Tensor extra) {
    }

    /**
     * The loss of one batch. Training needs no writing loop: the model reads the whole row once and guesses the next
     * token at every place at the same time; it cannot peek, because a token never looks ahead (Model.hiddenStates).
     * The model's output at place t is its guess for the token at t + 1, and only the
     * answer's tokens count. The output layer runs only where a token is scored, which saves 49,152 scores for
     * every prompt or padding token.
     */
    public static Losses loss(LanguageModel model, ModelKind kind, Batch batch) {
        Tensor hidden;  // (rows, length, 576): the last layer's numbers for every token
        Tensor extra;
        try (ModelKind.TrainingPass pass = kind.trainingPass(model, batch.real())) {  // MoE: told which tokens are real
            hidden = Model.hiddenStates(model, batch.ids());
            extra = pass.extraLoss();  // MoE's balance loss; 0 for the other kinds
        }
        int rows = batch.ids().length;
        int length = batch.ids()[0].length;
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
        return new Losses(Functions.crossEntropy(Model.scores(model, picked), ints(targets)), extra);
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

    /** A written answer: the text before the end token, and whether the model wrote that end token. */
    public record WrittenAnswer(String text, boolean finished) {
    }

    /**
     * Testing: the answer the model writes for each prompt, a batch at a time. The prompts are already in the chat
     * format (PromptFormat).
     */
    public static List<WrittenAnswer> answers(LanguageModel model, ByteLevelBpeTokenizer tokenizer,
                                              List<String> prompts, int batchSize, int maxNewTokens) {
        model.eval();  // test mode, the mirror of step(). No kind is needed: it changed the model when it was built
        return answersFrom((ids, end, pad, most) -> Model.write(model, ids, end, pad, most), tokenizer, prompts,
                           batchSize,
                           maxNewTokens);
    }

    /** The scores of written answers: exact (all 7 fields right), valid JSON, and each field on its own. */
    public static Map<String, Object> score(List<Example> examples, List<WrittenAnswer> written) {
        if (examples.size() != written.size()) {
            throw new IllegalArgumentException("one written answer per example is needed");
        }
        List<Map<String, Object>> right = new ArrayList<>();
        List<String> texts = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            right.add(examples.get(i).answer().toMap());
            texts.add(written.get(i).text());
        }
        return new StrictScorer().score(right, texts);
    }

    // ----- the answer loop itself, for any writer: Model.write, or a stand-in in the tests

    /** What writes the answers: Model.write with a model, or a stand-in in the tests. */
    public interface AnswerWriter {
        List<List<Integer>> generate(List<int[]> prompts, int endId, int padId, int maxNewTokens);
    }

    /** The same with any writer. An answer stops at the end token; finished says whether the writer wrote one. */
    public static List<WrittenAnswer> answersFrom(AnswerWriter writer, ByteLevelBpeTokenizer tokenizer,
                                                  List<String> prompts, int batchSize, int maxNewTokens) {
        if (batchSize < 1) {
            throw new IllegalArgumentException("batch must be at least 1");
        }
        int end = tokenizer.tokenId(PromptFormat.END);
        // SmolLM2 has no padding token, so the end token pads. That is safe: the mask hides the padding, and only
        // newly written tokens are checked for the end token.
        int pad = end;
        List<int[]> ids = new ArrayList<>();
        for (String prompt : prompts) {
            ids.add(ints(tokenizer.encode(prompt)));
        }
        List<WrittenAnswer> answers = new ArrayList<>();
        for (int start = 0; start < ids.size(); start += batchSize) {
            List<int[]> part = ids.subList(start, Math.min(ids.size(), start + batchSize));
            List<List<Integer>> written = writer.generate(part, end, pad, maxNewTokens);
            if (written.size() != part.size()) {
                throw new IllegalStateException("one answer per prompt was expected");
            }
            for (List<Integer> answer : written) {
                boolean finished = !answer.isEmpty() && answer.get(answer.size() - 1) == end;
                answers.add(new WrittenAnswer(FORMAT.answerPart(tokenizer.decode(answer)), finished));
            }
        }
        return answers;
    }

    private static int[] ints(List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }
}
