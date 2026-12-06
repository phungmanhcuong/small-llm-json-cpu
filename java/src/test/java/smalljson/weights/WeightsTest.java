package smalljson.weights;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Repo;

/** Weight files (Python: tests/test_weights.py), checked against files the Python version wrote. */
class WeightsTest {
    @TempDir
    Path tmp;

    @SuppressWarnings("unchecked")
    private static Map<String, Object> recorded() {
        return (Map<String, Object>) Repo.json("tests/fixtures/java/all_types.json");
    }

    private static int[] ints(List<?> numbers) {
        return numbers.stream().mapToInt(n -> ((Long) n).intValue()).toArray();
    }

    /** The recorded tensors, built in Java from their recorded values. */
    @SuppressWarnings("unchecked")
    private static Map<String, StoredTensor> recordedTensors() {
        Map<String, StoredTensor> tensors = new LinkedHashMap<>();
        Map<String, Object> all = (Map<String, Object>) recorded().get("tensors");
        for (Map.Entry<String, Object> one : all.entrySet()) {
            Map<String, Object> info = (Map<String, Object>) one.getValue();
            String dtype = (String) info.get("dtype");
            int[] shape = ints((List<?>) info.get("shape"));
            List<Object> values = (List<Object>) info.get("values");
            if (dtype.equals("F16")) {  // Java writes no F16: build its bytes from the recorded file instead
                tensors.put(one.getKey(), new SafetensorsFile(Repo.path("tests/fixtures/java/all_types.safetensors"))
                    .read().get(one.getKey()));
            } else {
                tensors.put(one.getKey(), StoredTensor.of(dtype, shape, values));
            }
        }
        return tensors;
    }

    @Test
    @SuppressWarnings("unchecked")
    void readsEveryNumberTypeAsPythonWroteIt() {
        Map<String, StoredTensor> read = new SafetensorsFile(Repo.path("tests/fixtures/java/all_types.safetensors"))
            .read();
        Map<String, Object> all = (Map<String, Object>) recorded().get("tensors");
        assertEquals(all.keySet(), read.keySet());
        for (Map.Entry<String, Object> one : all.entrySet()) {
            Map<String, Object> info = (Map<String, Object>) one.getValue();
            StoredTensor tensor = read.get(one.getKey());
            assertEquals(info.get("dtype"), tensor.dtype(), one.getKey());
            assertArrayEquals(ints((List<?>) info.get("shape")), tensor.shape(), one.getKey());
            assertEquals(info.get("values"), tensor.values(), one.getKey());
            List<Object> asFloats = new ArrayList<>();
            for (float value : tensor.toFloats()) {
                asFloats.add((double) value);
            }
            assertEquals(info.get("as_float32"), asFloats, one.getKey());
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void writesTheSameBytesAsPython() throws IOException {
        Map<String, String> metadata = (Map<String, String>) recorded().get("metadata");
        Path ours = tmp.resolve("ours.safetensors");
        new SafetensorsFile(ours).write(recordedTensors(), metadata, false);
        assertArrayEquals(Files.readAllBytes(Repo.path("tests/fixtures/java/all_types.safetensors")),
                          Files.readAllBytes(ours));
        Path half = tmp.resolve("half.safetensors");
        new SafetensorsFile(half).write(recordedTensors(), metadata, true);
        assertArrayEquals(Files.readAllBytes(Repo.path("tests/fixtures/java/all_types_bf16.safetensors")),
                          Files.readAllBytes(half));
    }

    @Test
    void sixteenBitWritingRoundsTheFloatsAndKeepsTheRest() {
        Map<String, StoredTensor> tensors = recordedTensors();
        Path path = tmp.resolve("w.safetensors");
        new SafetensorsFile(path).write(tensors, null, true);
        Map<String, Object> header = new SafetensorsFile(path).header();
        Map<String, StoredTensor> back = new SafetensorsFile(path).read();
        for (Map.Entry<String, StoredTensor> tensor : tensors.entrySet()) {
            String name = tensor.getKey();
            String dtype = tensor.getValue().dtype();
            if (List.of("F64", "F32", "F16").contains(dtype)) {
                assertEquals("BF16", ((Map<?, ?>) header.get(name)).get("dtype"), name);
                assertEquals("F32", back.get(name).dtype(), name);
                float[] rounded = tensor.getValue().toFloats();
                for (int i = 0; i < rounded.length; i++) {
                    rounded[i] = BFloat16.toFloat(BFloat16.fromFloat(rounded[i]));
                }
                assertArrayEquals(rounded, back.get(name).toFloats(), name);
            } else {
                assertEquals(dtype, back.get(name).dtype(), name);
                assertEquals(tensor.getValue().values(), back.get(name).values(), name);
            }
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void bfloat16RoundsExactlyLikePytorch() {
        Map<String, Object> reference = (Map<String, Object>) Repo.json("tests/fixtures/torch_reference/reference.json");
        Map<String, Object> cases = (Map<String, Object>) reference.get("bfloat16");
        List<Object> floats = (List<Object>) cases.get("float32_bits");
        List<Object> expected = (List<Object>) cases.get("bfloat16_bits");
        assertTrue(floats.size() > 100);
        for (int i = 0; i < floats.size(); i++) {
            float value = Float.intBitsToFloat((int) (long) (Long) floats.get(i));
            int bits = BFloat16.fromFloat(value);
            assertEquals(expected.get(i), (long) bits, "float bits " + floats.get(i));
            assertEquals(bits, BFloat16.fromFloat(BFloat16.toFloat(bits)));  // a bfloat16 number survives the trip
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void theFileFollowsTheFormat() throws IOException {
        for (int length = 1; length <= 8; length++) {  // 8 name lengths: the header's length takes every remainder
            Map<String, StoredTensor> tensors = new LinkedHashMap<>(recordedTensors());
            tensors.put("n".repeat(length), StoredTensor.ofFloats(new int[] {1}, new float[] {2}));
            Path path = tmp.resolve("w.safetensors");
            new SafetensorsFile(path).write(tensors, null, false);
            byte[] raw = Files.readAllBytes(path);
            long size = ByteBuffer.wrap(raw, 0, 8).order(ByteOrder.LITTLE_ENDIAN).getLong();
            assertEquals(0, size % 8, "the data must start at a multiple of 8");
            Map<String, Object> header = (Map<String, Object>) smalljson.util.Json.parse(
                new String(raw, 8, (int) size, StandardCharsets.UTF_8));
            assertEquals(Map.of("format", "pt"), header.remove("__metadata__"));
            List<long[]> spans = new ArrayList<>();
            for (Object one : header.values()) {
                Map<String, Object> info = (Map<String, Object>) one;
                List<Object> offsets = (List<Object>) info.get("data_offsets");
                long begin = (Long) offsets.get(0);
                spans.add(new long[] {begin, (Long) offsets.get(1)});
                assertEquals(0, begin % StoredTensor.SIZES.get(info.get("dtype")), "each tensor starts at a multiple "
                             + "of its number size");
            }
            spans.sort((a, b) -> Long.compare(a[0], b[0]));
            assertEquals(0, spans.get(0)[0]);
            for (int i = 1; i < spans.size(); i++) {
                assertEquals(spans.get(i - 1)[1], spans.get(i)[0], "no gaps");
            }
            assertEquals(raw.length - 8 - size, spans.get(spans.size() - 1)[1], "the data is fully used");
        }
    }

    @Test
    void readsAFileWrittenByHuggingFace() {
        Map<String, StoredTensor> tensors = new SafetensorsFile(Repo.path("tests/fixtures/tiny_llama/model.safetensors"))
            .read();
        assertEquals(1 + 4 * 9 + 1, tensors.size());  // embeddings, 4 layers of 9 tensors, final norm (tied output)
        assertArrayEquals(new int[] {96, 32}, tensors.get("model.embed_tokens.weight").shape());
        assertArrayEquals(new int[] {16, 32}, tensors.get("model.layers.0.self_attn.k_proj.weight").shape());
    }

    // ----- the format's rules (each was a finding of a Gemini review of the Python version)

    private Path writeRaw(String header, byte[] data) throws IOException {
        byte[] text = header.getBytes(StandardCharsets.UTF_8);
        ByteBuffer file = ByteBuffer.allocate(8 + text.length + data.length).order(ByteOrder.LITTLE_ENDIAN);
        file.putLong(text.length).put(text).put(data);
        Path path = tmp.resolve("raw.safetensors");
        Files.write(path, file.array());
        return path;
    }

    private static void refused(Path path, String words) {
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
                                                      () -> new SafetensorsFile(path).read());
        assertTrue(wrong.getMessage().contains(words), wrong.getMessage());
    }

    @Test
    void theReaderRefusesDamagedFiles() throws IOException {
        // 4 floats are 16 bytes, but the header says they take bytes 0 to 32
        refused(writeRaw("{\"__metadata__\":{\"format\":\"pt\"},\"w\":{\"dtype\":\"F32\",\"shape\":[4],"
                         + "\"data_offsets\":[0,32]}}", new byte[16]), "does not fit");
        Path cut = tmp.resolve("cut.safetensors");  // a header longer than the file
        Files.write(cut, ByteBuffer.allocate(10).order(ByteOrder.LITTLE_ENDIAN).putLong(100).put((byte) '{')
            .put((byte) '}').array());
        refused(cut, "complete");
        assertThrows(IllegalArgumentException.class, () -> new SafetensorsFile(cut).header());
        String two = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
            + "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        refused(writeRaw(two, new byte[16]), "overlap");
        refused(writeRaw("{}      ", "leftover".getBytes(StandardCharsets.UTF_8)), "fill");
        refused(writeRaw("[]", new byte[0]), "complete");
        refused(writeRaw("{\"x\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[0,1]}}", new byte[1]),
                "does not know");
        String twice = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
            + "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        refused(writeRaw(twice, new byte[4]), "twice");
        for (String metadata : List.of("{\"step\":100}", "\"oops\"")) {
            refused(writeRaw("{\"__metadata__\":" + metadata + "}", new byte[0]), "__metadata__");
        }
        assertTrue(new SafetensorsFile(writeRaw("{\"__metadata__\":null}", new byte[0])).read().isEmpty());
    }

    @Test
    void writingRules() throws IOException {
        StoredTensor two = StoredTensor.ofFloats(new int[] {2}, new float[] {1, 1});
        Path path = tmp.resolve("w.safetensors");
        new SafetensorsFile(path).write(Map.of("w", two), Map.of(), false);  // empty notes stay empty
        assertEquals(Map.of(), new SafetensorsFile(path).header().get("__metadata__"));
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
            () -> new SafetensorsFile(tmp.resolve("a.safetensors")).write(Map.of("w", two), Map.of("step", 100), false));
        assertTrue(wrong.getMessage().contains("text to text"));
        wrong = assertThrows(IllegalArgumentException.class,
            () -> new SafetensorsFile(tmp.resolve("b.safetensors")).write(Map.of("__metadata__", two), null, false));
        assertTrue(wrong.getMessage().contains("__metadata__"));
        Map<String, StoredTensor> tied = new LinkedHashMap<>();
        tied.put("embed", two);
        tied.put("head", two);
        wrong = assertThrows(IllegalArgumentException.class,
            () -> new SafetensorsFile(tmp.resolve("clash.safetensors")).write(tied, null, false));
        assertTrue(wrong.getMessage().contains("share memory"));
        assertFalse(Files.exists(tmp.resolve("clash.safetensors")));
        wrong = assertThrows(IllegalArgumentException.class, () -> new StoredTensor("C64", new int[] {1}, new byte[8]));
        assertTrue(wrong.getMessage().contains("cannot be stored"));
    }

    @Test
    void aFailedRenameLeavesNoTemporaryFile() throws IOException {
        Path folder = tmp.resolve("taken");
        Files.createDirectory(folder);  // a folder already has the file's name, so the last step, the rename, fails
        assertThrows(UncheckedIOException.class, () -> new SafetensorsFile(folder)
            .write(Map.of("w", StoredTensor.ofFloats(new int[] {2}, new float[2])), null, false));
        try (var names = Files.list(tmp)) {
            assertEquals(List.of("taken"), names.map(p -> p.getFileName().toString()).collect(Collectors.toList()));
        }
    }
}
