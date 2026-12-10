package smalljson.support.storage;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import smalljson.parts.data.Example;
import smalljson.text.Json;
import smalljson.text.PythonText;

/** A data file with one JSON object per line, such as {"message": "...", "answer": {...}}. */
public final class JsonlFile {
    private final Path path;

    public JsonlFile(Path path) {
        this.path = path;
    }

    /** The rows, skipping blank lines. */
    @SuppressWarnings("unchecked")
    public List<Map<String, Object>> rows() {
        List<Map<String, Object>> rows = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            for (String line = reader.readLine(); line != null; line = reader.readLine()) {
                if (!PythonText.strip(line).isEmpty()) {
                    rows.add((Map<String, Object>) Json.parse(line));
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return rows;
    }

    public List<Example> examples() {
        List<Example> examples = new ArrayList<>();
        for (Map<String, Object> row : rows()) {
            examples.add(Example.fromMap(row));
        }
        return examples;
    }
}
