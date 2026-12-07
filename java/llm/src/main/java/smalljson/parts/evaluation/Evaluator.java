package smalljson.parts.evaluation;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.math.numbers.Rounding;
import smalljson.parts.data.Answer;
import smalljson.parts.data.Example;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.layers.Module;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.support.storage.JsonlFile;

/**
 * Makes a model answer test messages, many at a time, and keeps what it wrote (Python: Evaluator in evaluation.py).
 * It cuts each answer at the end token and notes whether the model wrote one ({@code finished}, saved only to help
 * read mistakes). The scorer looks only at the text.
 */
public final class Evaluator {
    /** What writes the answers: a model's generate(). Tests can put a stand-in here. */
    public interface AnswerWriter {
        List<List<Integer>> generate(List<int[]> prompts, int endId, int padId, int maxNewTokens);
    }

    /** One answer: the text the model wrote before its end token, and whether it wrote that end token. */
    public record Answer(String text, boolean finished) {
    }

    private final Module model;
    private final AnswerWriter writer;
    private final ByteLevelBpeTokenizer tokenizer;
    private final int batch;
    private final int maxNewTokens;
    private final List<Example> shots;
    private final PromptFormat format = new PromptFormat();
    private final StrictScorer scorer = new StrictScorer();
    private final int endId;

    /** {@code shots}: worked examples for the prompt, for the untrained model only (empty for a trained one). */
    public Evaluator(Module model, AnswerWriter writer, ByteLevelBpeTokenizer tokenizer, int batch, int maxNewTokens,
                     List<Example> shots) {
        if (batch < 1) {
            throw new IllegalArgumentException("batch must be at least 1");
        }
        this.model = model;
        this.writer = writer;
        this.tokenizer = tokenizer;
        this.batch = batch;
        this.maxNewTokens = maxNewTokens;
        this.shots = List.copyOf(shots);
        this.endId = tokenizer.tokenId(PromptFormat.END);
    }

    public Evaluator(LanguageModel model, ByteLevelBpeTokenizer tokenizer, int batch, int maxNewTokens,
                     List<Example> shots) {
        this(model, model == null ? null : model::generate, tokenizer, batch, maxNewTokens, shots);
    }

    public int endId() {
        return endId;
    }

    String prompt(String message) {
        return shots.isEmpty() ? format.prompt(message) : format.promptWithExamples(message, shots);
    }

    /** What the model writes for each message (the text before its end token). */
    public List<String> answers(List<String> messages) {
        List<String> texts = new ArrayList<>();
        for (Answer answer : answersAndEndings(messages)) {
            texts.add(answer.text());
        }
        return texts;
    }

    /** For each message: what the model wrote, and whether it finished by writing the end token. */
    public List<Answer> answersAndEndings(List<String> messages) {
        if (model != null) {
            model.eval();  // test mode, the mirror of the trainer's step, which switches training mode on
        }
        List<int[]> prompts = new ArrayList<>();
        for (String message : messages) {
            prompts.add(tokenizer.encode(prompt(message)).stream().mapToInt(Integer::intValue).toArray());
        }
        List<Answer> outputs = new ArrayList<>();
        for (int start = 0; start < prompts.size(); start += batch) {
            // SmolLM2 has no padding token, so the end token also fills the padding. That is safe: the mask hides the
            // padding, and generate() stops a row only on the tokens it writes, never on the prompt's padding.
            List<int[]> part = prompts.subList(start, Math.min(prompts.size(), start + batch));
            List<List<Integer>> written = writer.generate(part, endId, endId, maxNewTokens);
            if (written.size() != part.size()) {
                throw new IllegalStateException("one answer per prompt was expected");
            }
            for (List<Integer> ids : written) {
                boolean finished = !ids.isEmpty() && ids.get(ids.size() - 1) == endId;
                outputs.add(new Answer(format.answerPart(tokenizer.decode(ids)), finished));
            }
        }
        return outputs;
    }

    /** The name a test's answers are saved under: a short trial run gets its own ("test_new_first10"). */
    static String outputName(Path path, int limit) {
        String name = path.getFileName().toString();
        String stem = name.contains(".") ? name.substring(0, name.lastIndexOf('.')) : name;
        return stem + (limit > 0 ? "_first" + limit : "");
    }

    /**
     * Answers the messages of a test file, saves predictions_NAME.jsonl in outFolder, and returns the scores. limit 0
     * means every row; a positive limit, the first limit rows.
     */
    public Map<String, Object> testFile(Path path, Path outFolder, int limit) {
        if (limit < 0) {
            throw new IllegalArgumentException("limit must be 0 (every row) or more");
        }
        List<Example> examples = new JsonlFile(path).examples();
        if (limit > 0) {
            examples = examples.subList(0, Math.min(limit, examples.size()));
        }
        long started = System.nanoTime();
        List<String> messages = new ArrayList<>();
        for (Example example : examples) {
            messages.add(example.message());
        }
        List<Answer> outputs = answersAndEndings(messages);
        List<Map<String, Object>> answers = new ArrayList<>();
        List<String> texts = new ArrayList<>();
        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            answers.add(examples.get(i).answer().toMap());
            texts.add(outputs.get(i).text());
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("message", examples.get(i).message());
            row.put("answer", examples.get(i).answer().toMap());
            row.put("output", outputs.get(i).text());
            row.put("finished", outputs.get(i).finished());
            rows.add(row);
        }
        Map<String, Object> result = scorer.score(answers, texts);
        result.put("seconds", Rounding.round((System.nanoTime() - started) / 1e9, 1));
        new JsonlFile(outFolder.resolve("predictions_" + outputName(path, limit) + ".jsonl")).writeRows(rows);
        return result;
    }
}
