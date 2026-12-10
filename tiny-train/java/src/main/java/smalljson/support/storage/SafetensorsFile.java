package smalljson.support.storage;

import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.text.Json;

/**
 * Reading and writing .safetensors weight files with plain Java (Python: support/weights.py). The format is simple:
 *
 * <pre>
 *   8 bytes   the length of the header (a little-endian unsigned number)
 *   header    JSON: for every tensor its number type, shape, and where its bytes are
 *   data      all the tensors' bytes, one after another, with no gaps
 * </pre>
 */
public final class SafetensorsFile {
    private final Path path;

    public SafetensorsFile(Path path) {
        this.path = path;
    }

    /** A file that breaks the format. */
    public static final class FormatException extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;

        FormatException(String message) {
            super(message);
        }
    }

    private FormatException wrong(String what) {
        return new FormatException(path + ": " + what);
    }

    /** The header, checked: the tensors' places and the notes under "__metadata__". */
    public Map<String, Object> header() {
        try (FileChannel file = FileChannel.open(path, StandardOpenOption.READ)) {
            return readHeader(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * The 8-byte length, then the JSON header; both checked against the file's real size. The optional
     * "__metadata__" entry must map text to text, as the safetensors package requires.
     */
    @SuppressWarnings("unchecked")
    private Map<String, Object> readHeader(FileChannel file) throws IOException {
        long fileSize = file.size();
        ByteBuffer start = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        boolean complete = file.read(start, 0) == 8;
        long size = complete ? start.getLong(0) : -1;  // negative: more than 2^63 bytes, surely not complete
        if (!complete || size < 0 || size > Math.min(fileSize - 8, 100_000_000)) {
            throw wrong("not a complete safetensors file");
        }
        ByteBuffer raw = ByteBuffer.allocate((int) size);
        file.read(raw, 8);
        if (raw.position() != size || size == 0 || raw.get(0) != '{') {  // "{": the header must be a JSON object
            throw wrong("not a complete safetensors file");
        }
        String text;
        try {
            text = StandardCharsets.UTF_8.newDecoder().decode(raw.flip()).toString();
        } catch (CharacterCodingException e) {
            throw wrong("the header is not UTF-8 text");
        }
        Object header;
        try {  // a name written twice is refused: the format does not allow it
            header = Json.parseStrict(text, false);
        } catch (Json.JsonException e) {
            throw wrong(e.getMessage().contains("twice") ? "a name appears twice in the safetensors header"
                                                         : "the header is not valid JSON: " + e.getMessage());
        }
        if (!(header instanceof Map)) {
            throw wrong("the header must be a JSON object");
        }
        Object metadata = ((Map<String, Object>) header).get("__metadata__");
        if (metadata == null) {  // missing, or written as null: no notes (the safetensors package reads both so)
            metadata = Map.of();
        }
        if (!(metadata instanceof Map) || !((Map<?, ?>) metadata).values().stream().allMatch(v -> v instanceof String)) {
            throw wrong("__metadata__ must map text to text");
        }
        return (Map<String, Object>) header;
    }

    /** Every tensor of the file, in file header order. A bfloat16 tensor becomes a 32-bit one, as in Python. */
    @SuppressWarnings("unchecked")
    public Map<String, StoredTensor> read() {
        try (FileChannel file = FileChannel.open(path, StandardOpenOption.READ)) {
            Map<String, Object> header = readHeader(file);
            long dataStart = 8 + headerLength(file);
            long dataSize = file.size() - dataStart;
            Map<String, Map<String, Object>> places = new LinkedHashMap<>();
            for (Map.Entry<String, Object> entry : header.entrySet()) {
                if (!entry.getKey().equals("__metadata__")) {
                    if (!(entry.getValue() instanceof Map)) {
                        throw wrong("tensor " + entry.getKey() + " does not fit its place in the file");
                    }
                    places.put(entry.getKey(), (Map<String, Object>) entry.getValue());
                }
            }
            checkPlaces(places, dataSize);
            Map<String, StoredTensor> tensors = new LinkedHashMap<>();
            for (Map.Entry<String, Map<String, Object>> place : places.entrySet()) {
                Map<String, Object> info = place.getValue();
                long[] offsets = offsets(place.getKey(), info);
                ByteBuffer bytes = ByteBuffer.allocate((int) (offsets[1] - offsets[0]));
                while (bytes.hasRemaining()) {
                    if (file.read(bytes, dataStart + offsets[0] + bytes.position()) < 0) {
                        throw wrong("the file is shorter than expected");
                    }
                }
                StoredTensor tensor = new StoredTensor((String) info.get("dtype"), shape(info), bytes.array());
                if (tensor.dtype().equals("BF16")) {
                    tensor = StoredTensor.ofFloats(tensor.shape(), tensor.toFloats());
                }
                tensors.put(place.getKey(), tensor);
            }
            return tensors;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Every tensor as 32-bit floats, as the models use them. */
    public Map<String, float[]> readFloats() {
        Map<String, float[]> floats = new LinkedHashMap<>();
        for (Map.Entry<String, StoredTensor> tensor : read().entrySet()) {
            floats.put(tensor.getKey(), tensor.getValue().toFloats());
        }
        return floats;
    }

    private static long headerLength(FileChannel file) throws IOException {
        ByteBuffer start = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        file.read(start, 0);
        return start.getLong(0);
    }

    private long[] offsets(String name, Map<String, Object> info) {
        Object offsets = info.get("data_offsets");
        if (!(offsets instanceof List) || ((List<?>) offsets).size() != 2
                || !(((List<?>) offsets).get(0) instanceof Long) || !(((List<?>) offsets).get(1) instanceof Long)) {
            throw wrong("tensor " + name + " does not fit its place in the file");
        }
        return new long[] {(Long) ((List<?>) offsets).get(0), (Long) ((List<?>) offsets).get(1)};
    }

    private int[] shape(Map<String, Object> info) {
        List<?> sizes = (List<?>) info.get("shape");
        int[] shape = new int[sizes.size()];
        for (int i = 0; i < shape.length; i++) {
            shape[i] = Math.toIntExact((Long) sizes.get(i));
        }
        return shape;
    }

    /**
     * 1. Each tensor's place fits its number type and shape. 2. In file order, each tensor starts exactly where the
     * last one ended, and together they fill the data.
     */
    private void checkPlaces(Map<String, Map<String, Object>> places, long size) {
        List<long[]> spans = new ArrayList<>();
        for (Map.Entry<String, Map<String, Object>> place : places.entrySet()) {
            String name = place.getKey();
            Map<String, Object> info = place.getValue();
            if (!StoredTensor.SIZES.containsKey(info.get("dtype"))) {
                throw wrong("tensor " + name + " has the number type " + Json.dumps(info.get("dtype"))
                            + ", which this reader does not know");
            }
            long[] offsets = offsets(name, info);
            long count = 1;
            boolean fits = info.get("shape") instanceof List;
            for (Object one : fits ? (List<?>) info.get("shape") : List.of()) {
                fits &= one instanceof Long && (Long) one >= 0;
                if (fits) {
                    try {
                        count = Math.multiplyExact(count, (Long) one);
                    } catch (ArithmeticException tooBig) {
                        fits = false;
                    }
                }
            }
            if (!fits || !(0 <= offsets[0] && offsets[0] <= offsets[1] && offsets[1] <= size)
                    || offsets[1] - offsets[0] != count * StoredTensor.SIZES.get(info.get("dtype"))) {
                throw wrong("tensor " + name + " does not fit its place in the file");
            }
            spans.add(offsets);
        }
        spans.sort((a, b) -> a[0] != b[0] ? Long.compare(a[0], b[0]) : Long.compare(a[1], b[1]));
        long cursor = 0;
        for (long[] span : spans) {
            if (span[0] != cursor) {
                throw wrong("the tensors overlap, leave gaps, or do not fill the file");
            }
            cursor = span[1];
        }
        if (cursor != size) {
            throw wrong("the tensors overlap, leave gaps, or do not fill the file");
        }
    }

    /**
     * Writes the tensors. {@code bfloat16}: store every floating-point tensor in 16 bits (rounded to the nearest),
     * which halves the file: the release models are stored this way. {@code metadata}: notes saved with the
     * weights; the format allows only text, as keys and as values (null means {"format": "pt"}).
     *
     * <p>Bigger number types come first, so every tensor starts at a multiple of its own size. The file is written
     * under a temporary name and then renamed, so a failed write never leaves half a file.
     */
    public void write(Map<String, StoredTensor> tensors, Map<String, ?> metadata, boolean bfloat16) {
        Map<String, ?> notes = metadata == null ? Map.of("format", "pt") : metadata;
        if (tensors.containsKey("__metadata__") || !notes.values().stream().allMatch(v -> v instanceof String)) {
            throw new IllegalArgumentException("no tensor may be called __metadata__, and metadata must map text "
                                               + "to text");
        }
        Map<byte[], String> owners = new IdentityHashMap<>();  // two names with the same bytes: a tied weight?
        for (Map.Entry<String, StoredTensor> tensor : tensors.entrySet()) {
            String other = owners.put(tensor.getValue().bytes(), tensor.getKey());
            if (other != null && tensor.getValue().size() > 0) {
                throw new IllegalArgumentException(other + " and " + tensor.getKey()
                                                   + " share memory (a tied weight?): save only one of them");
            }
        }
        List<Map.Entry<String, StoredTensor>> items = new ArrayList<>();
        for (Map.Entry<String, StoredTensor> tensor : tensors.entrySet()) {
            StoredTensor stored = tensor.getValue();
            boolean floating = List.of("F64", "F32", "F16", "BF16").contains(stored.dtype());
            if (bfloat16 && floating) {
                stored = StoredTensor.ofBfloat16(stored.shape(), stored.toFloats());
            }
            items.add(Map.entry(tensor.getKey(), stored));
        }
        items.sort((a, b) -> {  // bigger number types first, then by name (code point order, as Python sorts)
            int bySize = Integer.compare(StoredTensor.SIZES.get(b.getValue().dtype()),
                                         StoredTensor.SIZES.get(a.getValue().dtype()));
            return bySize != 0 ? bySize : compareCodePoints(a.getKey(), b.getKey());
        });
        Map<String, Object> header = new LinkedHashMap<>();
        header.put("__metadata__", notes);
        long offset = 0;
        for (Map.Entry<String, StoredTensor> item : items) {
            Map<String, Object> info = new LinkedHashMap<>();
            info.put("dtype", item.getValue().dtype());
            List<Integer> shape = new ArrayList<>();
            for (int size : item.getValue().shape()) {
                shape.add(size);
            }
            info.put("shape", shape);
            info.put("data_offsets", List.of(offset, offset + item.getValue().bytes().length));
            header.put(item.getKey(), info);
            offset += item.getValue().bytes().length;
        }
        StringBuilder text = new StringBuilder(Json.compact(header));
        while (text.length() % 8 != 0) {  // pad the header, so the data starts at a multiple of 8
            text.append(' ');
        }
        byte[] headerBytes = text.toString().getBytes(StandardCharsets.UTF_8);
        try {
            Path folder = path.toAbsolutePath().getParent();
            Files.createDirectories(folder);
            Path part = Files.createTempFile(folder, "." + path.getFileName() + ".", "");
            try {
                try (OutputStream out = Files.newOutputStream(part)) {
                    out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(headerBytes.length)
                                  .array());
                    out.write(headerBytes);
                    for (Map.Entry<String, StoredTensor> item : items) {
                        out.write(item.getValue().bytes());
                    }
                }
                Files.move(part, path, StandardCopyOption.ATOMIC_MOVE);  // like rename(): fails onto a folder
            } finally {
                Files.deleteIfExists(part);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Python's string order: by Unicode code point (Java's compareTo orders by 16-bit halves). */
    static int compareCodePoints(String a, String b) {
        int[] x = a.codePoints().toArray();
        int[] y = b.codePoints().toArray();
        for (int i = 0; i < Math.min(x.length, y.length); i++) {
            if (x[i] != y[i]) {
                return Integer.compare(x[i], y[i]);
            }
        }
        return Integer.compare(x.length, y.length);
    }
}
