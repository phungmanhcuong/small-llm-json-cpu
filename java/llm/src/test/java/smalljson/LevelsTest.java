package smalljson;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

/**
 * The levels hold: the core page uses the parts; the parts use other parts; neither ever uses support (the jobs and
 * the files), and neither reads or writes files. Inside the parts, the way is one-way: the small value classes, then layers, then
 * the model, then the kinds. The check reads the code itself without its comments, so a full class name in the code counts too.
 */
class LevelsTest {
    private static final Path MAIN = Repo.path("java/llm/src/main/java");

    /**
     * The classes that read or write files, and the wildcard imports that could hide them: java.io (File also matches
     * FileReader and the like), java.nio, java.util's Formatter, zip, jar and logging, and java.net (a file: address
     * opens a file too). The rules guard against mistakes; they are not a sandbox: reflection, native code or running
     * another program are not checked.
     */
    private static final String FILES = "java\\s*\\.\\s*nio\\s*\\.\\s*(file|channels|\\*)"
        + "|java\\s*\\.\\s*io\\s*\\.\\s*(File|RandomAccessFile|PrintWriter|PrintStream|\\*)"
        + "|java\\s*\\.\\s*util\\s*\\.\\s*(Formatter|zip|jar|logging|\\*)"
        + "|java\\s*\\.\\s*net\\b";
    /** The jobs and files (support or Main), named in any way: a space or a comment may sit around a dot. */
    private static final String SUPPORT = "smalljson\\s*\\.\\s*(support\\s*\\.|Main\\b|\\*)";

    /** (where the file is, what it must never mention, why) */
    private static final String[][] RULES = {
        {"smalljson/core/", SUPPORT, "the core never uses support"},
        {"smalljson/parts/", SUPPORT, "the parts never use support"},
        {"smalljson/parts/", "smalljson\\s*\\.\\s*core\\s*\\.", "the parts never use the core page"},
        {"smalljson/core/", FILES, "the core never reads or writes files"},
        {"smalljson/parts/", FILES, "the parts never read or write files"},
        {"smalljson/parts/values/", "smalljson\\s*\\.\\s*parts\\s*\\.\\s*(?!values\\b)(\\w+|\\*)",
         "the small value classes come before every other part"},
        {"smalljson/parts/layers/", "smalljson\\s*\\.\\s*parts\\s*\\.\\s*(model|kinds)\\s*\\.",
         "layers come before the model and kinds"},
        {"smalljson/parts/model/", "smalljson\\s*\\.\\s*parts\\s*\\.\\s*kinds\\s*\\.", "the model comes before its kinds"},
    };

    /** The rules this file breaks, each as "file: why". */
    static List<String> broken(String file, String text) {
        List<String> found = new ArrayList<>();
        String code = withoutComments(text);
        for (String[] rule : RULES) {
            if (file.startsWith(rule[0]) && Pattern.compile(rule[1]).matcher(code).find()) {
                found.add(file + ": " + rule[2]);
            }
        }
        return found;
    }

    @Test
    void theLevelsHold() throws IOException {
        List<String> broken = new ArrayList<>();
        int[] perLevel = new int[3];
        List<Path> files;
        try (Stream<Path> walk = Files.walk(MAIN)) {
            files = walk.filter(p -> p.toString().endsWith(".java")).sorted().collect(Collectors.toList());
        }
        for (Path path : files) {
            String file = MAIN.relativize(path).toString().replace('\\', '/');
            perLevel[0] += file.startsWith("smalljson/core/") ? 1 : 0;
            perLevel[1] += file.startsWith("smalljson/parts/") ? 1 : 0;
            perLevel[2] += file.startsWith("smalljson/support/") ? 1 : 0;
            broken.addAll(broken(file, read(path)));
        }
        assertTrue(perLevel[0] >= 1 && perLevel[1] >= 20 && perLevel[2] >= 10, "the levels were not found under " + MAIN);
        assertEquals(List.of(), broken);
    }

    @Test
    void theCheckCatchesWhatItShould() {  // planted lines: each must be caught, and a comment must not count
        assertEquals(1, broken("smalljson/parts/data/X.java", "import smalljson.support.storage.JsonlFile;").size());
        assertEquals(1, broken("smalljson/parts/data/X.java",
                               "class X { Object f = smalljson.support.storage.Checkpoint.class; }").size());
        assertEquals(1, broken("smalljson/parts/training/X.java", "import smalljson.core.Training;").size());
        assertEquals(1, broken("smalljson/core/X.java", "import java.nio.file.Files;").size());
        assertEquals(1, broken("smalljson/parts/model/X.java", "import smalljson.parts.kinds.ModelKind;").size());
        assertEquals(1, broken("smalljson/parts/values/X.java", "import smalljson.parts.model.Block;").size());
        assertEquals(1, broken("smalljson/parts/values/X.java", "import smalljson.parts.layers.Linear;").size());
        assertEquals(1, broken("smalljson/parts/values/X.java", "import smalljson.parts.*;").size());
        assertEquals(0, broken("smalljson/parts/values/X.java", "import smalljson.parts.values.TokenIds;").size());
        assertEquals(0, broken("smalljson/parts/data/X.java", "// smalljson.support.storage reads the file").size());
        assertEquals(0, broken("smalljson/support/cli/X.java", "import smalljson.core.Training;").size());
        assertEquals(1, broken("smalljson/core/X.java", "import java.io.RandomAccessFile;").size());
        assertEquals(1, broken("smalljson/core/X.java", "import java.io.PrintWriter;").size());
        assertEquals(1, broken("smalljson/core/X.java", "import java.util.zip.ZipFile;").size());
        assertEquals(1, broken("smalljson/core/X.java", "import java.util.*;").size());
        assertEquals(1, broken("smalljson/parts/data/X.java", "import java.net.URI;").size());
        assertEquals(1, broken("smalljson/core/X.java", "class X { Object u = java.net.URI.create(\"x\"); }").size());
        assertEquals(1, broken("smalljson/parts/data/X.java", "class X { Object f = smalljson.support/* */.X.class; }").size());
        assertEquals(1, broken("smalljson/parts/data/X.java", "import smalljson.*;").size());
        assertEquals(1, broken("smalljson/parts/data/X.java", "import java.io.*;").size());
        assertEquals(1, broken("smalljson/core/X.java", "class X { smalljson.Main/* */m; }").size());
        assertEquals(1, broken("smalljson/parts/data/X.java",  // an escaped quote inside a text block
                               "class X { String s = \"\"\"\n\\\"\"\"\n\"\"\"; "
                               + "Object f = smalljson.support.X.class; }").size());
    }

    private static String read(Path path) {
        try {
            return Files.readString(path, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The code without its comments, strings and characters. */
    static String withoutComments(String text) {
        StringBuilder out = new StringBuilder();
        int i = 0;
        while (i < text.length()) {
            int from = i;
            if (text.startsWith("//", i)) {
                int end = text.indexOf('\n', i);
                i = end < 0 ? text.length() : end;
            } else if (text.startsWith("/*", i)) {
                int end = text.indexOf("*/", i + 2);
                i = end < 0 ? text.length() : end + 2;
            } else if (text.startsWith("\"\"\"", i)) {  // a text block: ends at the first """ not after a backslash
                i += 3;
                while (i < text.length() && !text.startsWith("\"\"\"", i)) {
                    i += text.charAt(i) == '\\' ? 2 : 1;
                }
                i += 3;
            } else if (text.charAt(i) == '"' || text.charAt(i) == '\'') {
                char quote = text.charAt(i++);
                while (i < text.length() && text.charAt(i) != quote) {
                    i += text.charAt(i) == '\\' ? 2 : 1;
                }
                i++;
            } else {
                out.append(text.charAt(i++));
            }
            if (i > from + 1 && out.length() > 0 && out.charAt(out.length() - 1) != ' ') {
                out.append(' ');  // what was cut out still separates the words around it
            }
        }
        return out.toString();
    }
}
