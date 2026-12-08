package smalljson.support.storage;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.URLConnection;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Downloading the pretrained model from Hugging Face with plain Java, once, into a local folder (Python:
 * support/hub.py).
 *
 * <p>Everything is pinned: one exact revision of the model, and the SHA-256 fingerprint of every file. So everyone
 * gets the same bytes, and a file that was changed or cut short is caught.
 */
public final class ModelFiles {
    public static final String BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct";
    public static final String REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac";
    /** The three files the project needs: the model's settings, its tokenizer and its weights. */
    public static final Map<String, String> EXPECTED_SHA256 = Map.of(
        "config.json", "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
        "tokenizer.json", "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        "model.safetensors", "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c");

    private final Path folder;
    private final String baseUrl;
    private final Map<String, String> files;

    /**
     * {@code cache}: the folder for downloads (null: $SMALLJSON_CACHE, or ~/.cache/smalljson, as in Python).
     * {@code baseUrl}: where the files are (null: Hugging Face). {@code files}: name to SHA-256 (null: EXPECTED_SHA256).
     */
    public ModelFiles(Path cache, String baseUrl, Map<String, String> files) {
        String fromEnvironment = System.getenv("SMALLJSON_CACHE");
        Path root = cache != null ? cache
            : fromEnvironment != null && !fromEnvironment.isEmpty() ? Path.of(fromEnvironment)
            : Path.of(System.getProperty("user.home"), ".cache", "smalljson");
        this.folder = root.resolve("SmolLM2-135M-Instruct-" + REVISION.substring(0, 7));
        String url = baseUrl != null ? baseUrl : "https://huggingface.co/" + BASE_MODEL + "/resolve/" + REVISION;
        int end = url.length();
        while (end > 0 && url.charAt(end - 1) == '/') {   // trailing slashes off, without a backtracking regex
            end--;
        }
        this.baseUrl = url.substring(0, end);
        this.files = new LinkedHashMap<>(files != null ? files : EXPECTED_SHA256);
        for (String name : this.files.keySet()) {
            if (name.isEmpty() || name.equals(".") || name.equals("..") || name.contains("/") || name.contains("\\")) {
                throw new IllegalArgumentException("each file name must be a plain name, without folders, so it "
                                                   + "stays in the cache folder");
            }
        }
    }

    public ModelFiles() {
        this(null, null, null);
    }

    public Path folder() {
        return folder;
    }

    public Map<String, String> files() {
        return files;
    }

    /** Downloads every missing or damaged file, checks all of them, and returns the folder. */
    public Path fetch() {
        try {
            Files.createDirectories(folder);
            for (Map.Entry<String, String> file : files.entrySet()) {
                Path path = folder.resolve(file.getKey());
                if (Files.exists(path) && sha256(path).equals(file.getValue())) {
                    continue;
                }
                System.out.println("downloading " + file.getKey() + " into " + folder + " ...");
                // A new temporary file for each download: a cut-off or wrong download never takes the file's name,
                // and two programs downloading at once do not write into the same file.
                Path part = Files.createTempFile(folder, "." + file.getKey() + ".", ".part");
                try {
                    download(baseUrl + "/" + file.getKey(), part);
                    if (!sha256(part).equals(file.getValue())) {
                        throw new IllegalStateException(file.getKey() + ": the downloaded file is not the pinned one "
                                                        + "(its SHA-256 differs)");
                    }
                    Files.move(part, path, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } finally {
                    Files.deleteIfExists(part);
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return folder;
    }

    private static void download(String url, Path path) throws IOException {
        URLConnection connection = URI.create(url).toURL().openConnection();  // https: and file: both work
        connection.setConnectTimeout(60_000);
        connection.setReadTimeout(60_000);
        try (InputStream in = connection.getInputStream(); OutputStream out = Files.newOutputStream(path)) {
            in.transferTo(out);
        }
    }

    /** The SHA-256 of a file, as 64 hex digits. */
    public static String sha256(Path path) {
        try (DigestInputStream in = new DigestInputStream(Files.newInputStream(path),
                                                          MessageDigest.getInstance("SHA-256"))) {
            in.transferTo(OutputStream.nullOutputStream());
            return HexFormat.of().formatHex(in.getMessageDigest().digest());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** A model folder for {@code source}: the base model's name (downloaded once) or a folder on this computer. */
    public static Path modelFolder(String source) {
        if (source.equals(BASE_MODEL) || source.equals("base")) {
            return new ModelFiles().fetch();
        }
        Path folder = Path.of(source);
        if (!Files.exists(folder.resolve("model.safetensors"))) {
            throw new IllegalArgumentException(folder + ": no model.safetensors here (give a model folder or "
                                               + BASE_MODEL + ")");
        }
        return folder;
    }
}
