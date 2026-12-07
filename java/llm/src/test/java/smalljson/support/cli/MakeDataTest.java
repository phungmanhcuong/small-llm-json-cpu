package smalljson.support.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Main;
import smalljson.support.storage.JsonlFile;

/** The make-data job on the command line (Python: test_command_line in tests/test_data.py). */
class MakeDataTest {
    @TempDir
    Path tmp;

    @Test
    void writesTheThreeFilesAndRefusesTrainOnlyWithoutAvoid() {
        assertEquals(0, Main.run(new String[] {"make-data", tmp.toString(), "--train", "30", "--test", "5"}));
        for (String name : List.of("train", "test_same", "test_new")) {
            int rows = new JsonlFile(tmp.resolve(name + ".jsonl")).rows().size();
            assertEquals(name.equals("train") ? 30 : 5, rows, name);
        }
        assertFalse(new JsonlFile(tmp.resolve("train.jsonl")).rows().get(0).isEmpty());
        assertEquals(2, Main.run(new String[] {"make-data", tmp.toString(), "--train-only"}));
        assertEquals(2, Main.run(new String[] {"make-data", "--nonsense"}));
        assertEquals(2, Main.run(new String[] {"no-such-job"}));
    }
}
