package smalljson.training;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import smalljson.architectures.common.Blocks.Block;
import smalljson.architectures.common.LanguageModel;
import smalljson.architectures.common.ModelKind;
import smalljson.checkpoint.Checkpoint;
import smalljson.engine.AdamW;
import smalljson.engine.Functions;
import smalljson.engine.Module;
import smalljson.engine.Parameter;
import smalljson.engine.Tensor;
import smalljson.task.Example;
import smalljson.tokenizer.ByteLevelBpeTokenizer;
import smalljson.util.PythonFloat;
import smalljson.util.PythonRandom;

/**
 * Fine-tunes a model of the given kind (already applied to the model), within a time limit (Python: Trainer in
 * training.py). Only the answer is scored, not the prompt: the model learns to write answers, not to repeat requests.
 */
public final class Trainer {
    private final LanguageModel model;
    private final ModelKind kind;
    private final ByteLevelBpeTokenizer tokenizer;
    private final TrainingSettings settings;
    private final List<Parameter> weights;
    private final AdamW optimizer;

    public Trainer(LanguageModel model, ModelKind kind, ByteLevelBpeTokenizer tokenizer, TrainingSettings settings) {
        if (settings.trainLayers != 0 && !kind.name().equals("dense")) {
            throw new IllegalArgumentException("train_layers works with the dense kind only: it would freeze the looped "
                                               + "gates, or the MoE routers and experts of the lower layers");
        }
        if (!settings.schedule.equals("steps") && !settings.schedule.equals("time")) {
            throw new IllegalArgumentException("unknown schedule '" + settings.schedule + "': use \"steps\" or \"time\"");
        }
        boolean finite = Double.isFinite(settings.minutes) && Double.isFinite(settings.lr)
            && Double.isFinite(settings.balanceWeight);
        if (!finite || settings.minutes <= 0 || settings.lr <= 0 || settings.warmup < 0 || settings.balanceWeight < 0
                || settings.batch < 1 || (settings.steps != null && settings.steps < 1)) {
            throw new IllegalArgumentException("minutes (a real number) and lr must be above 0, warmup and "
                                               + "balance_weight 0 or more, batch and steps at least 1");
        }
        this.model = model;
        this.kind = kind;
        this.tokenizer = tokenizer;
        this.settings = settings;
        this.weights = trainableWeights();
        this.optimizer = new AdamW(weights, settings.lr, 0.9, 0.95, 1e-8, 0.0);
    }

    public List<Parameter> weights() {
        return weights;
    }

    /**
     * Every weight (train_layers 0), or only the top train_layers layers and the final norm. With train_layers above 0,
     * the embedding table, and so the tied output layer, stays frozen.
     */
    private List<Parameter> trainableWeights() {
        int layers = settings.trainLayers;
        int count = model.backbone().layers().size();
        if (layers < 0 || layers > count) {
            throw new IllegalArgumentException("train_layers must be from 0 (every weight) to " + count);
        }
        for (Parameter weight : model.parameters()) {
            weight.setRequiresGrad(layers == 0);
        }
        if (layers > 0) {
            List<Module> parts = new ArrayList<>();
            for (int i = count - layers; i < count; i++) {
                Block layer = model.backbone().layers().get(i);
                parts.add(layer);
            }
            parts.add(model.backbone().norm());
            for (Module part : parts) {
                for (Parameter weight : part.parameters()) {
                    weight.setRequiresGrad(true);
                }
            }
        }
        List<Parameter> trainable = new ArrayList<>();
        for (Parameter weight : model.parameters()) {
            if (weight.requiresGrad()) {
                trainable.add(weight);
            }
        }
        return trainable;
    }

    /** The answer loss and the kind's extra loss for one batch. */
    public record Losses(Tensor answer, Tensor extra) {
    }

    /**
     * The answer loss (cross-entropy on the answer tokens) and the kind's extra loss, for one batch. The output layer
     * runs only where a token is scored: that saves working out 49,152 scores for every prompt and padding token.
     * The shift: the hidden state at position t predicts the label at t + 1.
     */
    public Losses losses(Batcher.Batch batch) {
        ModelKind.Pass pass = kind.trainingPass(model, batch.ids(), batch.real());
        Tensor hidden = pass.hidden();
        int rows = batch.ids().length;
        int length = batch.ids()[0].length;
        List<Integer> scored = new ArrayList<>();
        List<Integer> targets = new ArrayList<>();
        for (int b = 0; b < rows; b++) {
            for (int t = 0; t + 1 < length; t++) {  // position t predicts token t + 1
                if (batch.labels()[b][t + 1] != Batcher.NOT_SCORED) {
                    scored.add(b * length + t);
                    targets.add(batch.labels()[b][t + 1]);
                }
            }
        }
        Tensor picked = hidden.reshape(rows * length, hidden.dim(-1)).rows(toArray(scored));
        return new Losses(Functions.crossEntropy(model.lmHead().forward(picked), toArray(targets)), pass.extraLoss());
    }

    private static int[] toArray(List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * One step of the usual training loop: clear the old gradients, compute the loss, run the backward pass, clip the
     * gradients, move the weights. Returns the answer loss, for the run log.
     */
    public float trainStep(Batcher.Batch batch, double lr) {
        model.train(true);  // training mode: a loaded model starts in test mode, where MoE gives no balance loss
        optimizer.setLr(lr);
        optimizer.zeroGrad();  // before the step, so no old gradient can sneak in
        Losses losses = losses(batch);
        losses.answer().add(losses.extra().mul((float) settings.balanceWeight)).backward();
        AdamW.clipGradNorm(weights, 1.0);
        optimizer.step();
        return losses.answer().item();
    }

    /**
     * Runs the steps and returns the run record (with the loss, time and learning rate of every step). The clock
     * starts at the first step; the loop stops before a step would end past the time limit. A speed test
     * (speedtest above 0) trains for real: the model and the optimizer have changed afterwards.
     */
    public Map<String, Object> train(List<Example> examples, int speedtest) {
        if (speedtest < 0) {
            throw new IllegalArgumentException("speedtest must be 0 (train for real) or more");
        }
        Iterator<Batcher.Batch> batches = new Batcher(examples, tokenizer, settings.batch,
                                                      new PythonRandom(settings.seed)).iterator();
        int planned = speedtest > 0 ? speedtest : settings.plannedSteps();
        double limit = settings.minutes * 60;
        boolean clock = settings.schedule.equals("time") && speedtest == 0;
        Schedule schedule = clock ? new Schedule.Time(limit, settings.warmup) : new Schedule.Steps(planned, settings.warmup);
        model.train(true);
        List<Map<String, Object>> log = new ArrayList<>();
        long started = System.nanoTime();
        double stepSeconds = 0;
        String stop = speedtest > 0 ? "speed test done" : "planned steps done";
        try {
            for (int step = 0; step < planned; step++) {
                double elapsed = (System.nanoTime() - started) / 1e9;
                if (speedtest == 0 && elapsed + stepSeconds > limit) {
                    stop = "time limit: the next step would end after " + PythonFloat.repr(settings.minutes) + " minutes";
                    break;
                }
                double scale = schedule.scale(step, elapsed);
                long begin = System.nanoTime();
                Batcher.Batch batch = batches.next();
                float loss = trainStep(batch, settings.lr * scale);
                stepSeconds = (System.nanoTime() - begin) / 1e9;
                // "loss" is the answer loss only, so it can be compared across the three kinds
                Map<String, Object> row = new LinkedHashMap<>();
                row.put("step", step + 1);
                row.put("loss", round(loss, 4));
                row.put("seconds", round(stepSeconds, 2));
                row.put("tokens", batch.tokens());
                row.put("lr", settings.lr * scale);
                log.add(row);
                System.out.printf(Locale.ROOT, "step %4d  loss %.4f  %5.2f s  elapsed %6.1f s%n", step + 1, loss,
                                  stepSeconds, (System.nanoTime() - started) / 1e9);
                System.out.flush();
            }
        } finally {  // test mode again even after an error: in training mode, the MoE layers keep making balance losses
            model.eval();
        }
        Map<String, Object> run = new LinkedHashMap<>();
        run.put("arch", kind.toMap());
        run.put("weights", String.format(Locale.ROOT, "%,d weights", Checkpoint.countWeights(model)));
        run.put("steps_done", log.size());
        run.put("steps_planned", planned);
        run.put("stop", stop);
        run.put("training_seconds", round((System.nanoTime() - started) / 1e9, 1));
        run.put("examples_seen", log.size() * settings.batch);
        run.put("train_rows", examples.size());
        run.put("training_settings", settings.toMap());
        run.put("log", log);
        return run;
    }

    /** Python's round(value, digits): the nearest decimal with that many digits (a tie goes to the even one). */
    public static double round(double value, int digits) {
        if (!Double.isFinite(value)) {
            return value;
        }
        return new BigDecimal(value).setScale(digits, RoundingMode.HALF_EVEN).doubleValue();
    }
}
