package smalljson.support.cli;

import smalljson.math.Matrix;

/** A tip for the jobs that run the model: Java without its vector module does the matrix math about 5x slower. */
public final class Speed {
    private static boolean noted;

    private Speed() {
    }

    /** Once per run: the tip, when Java runs without the vector module. */
    public static void note() {
        if (!Matrix.VECTORS && !noted) {
            noted = true;
            System.err.println("note: Java runs without its vector module, so the matrix math is about 5 times slower;"
                               + " start Java with --add-modules jdk.incubator.vector, as tiny-train/java/smalljson.sh does");
        }
    }
}
