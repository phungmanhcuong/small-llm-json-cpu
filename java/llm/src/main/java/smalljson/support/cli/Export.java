package smalljson.support.cli;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;

import smalljson.support.storage.Checkpoint;
import smalljson.text.PythonFormat;

/**
 * Pack a trained model for a release: half-size weights, tokenizer, training record (Python: export_model.py). The
 * weights are saved in bfloat16 (16-bit), which halves the download; try and evaluate load them back as 32-bit
 * numbers. Score the exported folder afterwards, so the published numbers belong to the files people download.
 */
public final class Export {
    public static final String USAGE = "export MODEL_FOLDER OUT_FOLDER\n  export model_r3 small-llm-json-model";

    private Export() {
    }

    public static void run(String[] args) {
        if (args.length != 2) {
            throw new Arguments.UsageError("give a model folder and a new folder for the release");
        }
        Path source = Path.of(args[0]);
        Path out = Path.of(args[1]);
        if (Files.exists(out)) {
            throw new Arguments.UsageError(out + " already exists; nothing was changed");
        }
        Checkpoint.Loaded loaded = new Checkpoint(source).load();
        new Checkpoint(out).save(loaded.model(), loaded.kind(), source.resolve("tokenizer.json"), true);
        try {
            Files.copy(source.resolve("run.json"), out.resolve("training_run.json"));
            long bytes;
            try (Stream<Path> files = Files.list(out)) {
                bytes = files.mapToLong(file -> file.toFile().length()).sum();
            }
            System.out.println(out + ": " + PythonFormat.fixed(bytes / 1e6, 0) + " MB");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
