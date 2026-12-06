package smalljson;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import smalljson.util.Json;

/**
 * Finds the shared files of the repo (tests/fixtures, data, runs) for the tests. The Java tests check the Java
 * version against files that the Python version made, so they read them from the repo's top folder.
 */
public final class Repo {
    private static final Path ROOT = findRoot();

    private Repo() {
    }

    private static Path findRoot() {
        Path folder = Path.of("").toAbsolutePath();
        while (folder != null) {
            if (Files.isDirectory(folder.resolve("smalljson")) && Files.isDirectory(folder.resolve("java"))) {
                return folder;
            }
            folder = folder.getParent();
        }
        throw new IllegalStateException("run the tests from inside the repo (the folder with smalljson/ and java/)");
    }

    /** A file or folder of the repo, given by its path from the top folder. */
    public static Path path(String relative) {
        return ROOT.resolve(relative);
    }

    public static String text(String relative) {
        try {
            return Files.readString(path(relative), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public static Object json(String relative) {
        return Json.parse(text(relative));
    }
}
