package smalljson.support.storage;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The downloader must check every byte (Python: the download tests of tests/test_weights.py). */
class ModelFilesTest {
    @TempDir
    Path tmp;

    @Test
    void downloadChecksEveryFile() throws IOException {
        Path remote = Files.createDirectory(tmp.resolve("remote"));
        Files.writeString(remote.resolve("config.json"), "{\"a\": 1}", StandardCharsets.UTF_8);
        String digest = ModelFiles.sha256(remote.resolve("config.json"));
        assertEquals("f9d86028c6e0d64e225186f96acb69338b2c59764df79162107f5c4bb34d1310", digest);  // from shasum
        ModelFiles hub = new ModelFiles(tmp.resolve("cache"), remote.toUri() + "/", Map.of("config.json", digest));
        Path folder = hub.fetch();
        assertEquals("{\"a\": 1}", Files.readString(folder.resolve("config.json")));
        Files.writeString(folder.resolve("config.json"), "damaged");
        hub.fetch();  // a damaged file is downloaded again
        assertEquals("{\"a\": 1}", Files.readString(folder.resolve("config.json")));
        Files.writeString(remote.resolve("config.json"), "{\"a\": 2}");  // the remote file changed: refuse it
        Files.delete(folder.resolve("config.json"));
        IllegalStateException wrong = assertThrows(IllegalStateException.class, hub::fetch);
        assertTrue(wrong.getMessage().contains("SHA-256"));
        assertFalse(Files.exists(folder.resolve("config.json")));  // the wrong file never landed
        try (var left = Files.list(folder)) {
            assertEquals(0, left.count());  // and no .part file is left behind
        }
    }

    @Test
    void fileNamesWithFoldersAreRefusedAndAnEmptyListDownloadsNothing() {
        for (String name : new String[] {"sub/config.json", "../config.json", ".."}) {
            IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
                () -> new ModelFiles(tmp, null, Map.of(name, "0".repeat(64))));
            assertTrue(wrong.getMessage().contains("plain name"));
        }
        assertTrue(new ModelFiles(tmp, null, Map.of()).files().isEmpty());
        assertEquals(tmp.resolve("SmolLM2-135M-Instruct-12fd25f"), new ModelFiles(tmp, null, null).folder());
    }
}
