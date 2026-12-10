package smalljson.math;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.concurrent.Future;

/**
 * The worker threads that the big loops share (the matrix multiply, the optimizer). Python's version sets the
 * number of threads with --threads (OMP_NUM_THREADS); this is the same setting. One per CPU core by default.
 */
public final class Threads {
    /** A piece of a loop: the numbers from start (included) to end (not included). */
    public interface Range {
        void run(int start, int end);
    }

    /** The fewest numbers a thread gets in a simple loop: smaller loops run in one go, on the calling thread. */
    public static final int PIECE = 1 << 15;

    private static int count = Runtime.getRuntime().availableProcessors();
    private static ForkJoinPool pool = new ForkJoinPool(count);

    private Threads() {
    }

    /** Use this many threads from now on. */
    public static synchronized void use(int threads) {
        if (threads < 1) {
            throw new IllegalArgumentException("threads must be at least 1");
        }
        if (threads != count) {
            pool.shutdown();
            count = threads;
            pool = new ForkJoinPool(threads);
        }
    }

    public static synchronized int count() {
        return count;
    }

    /**
     * Runs body on pieces of 0..n, several at once, and returns when every piece is done. A piece has at least
     * {@code smallest} numbers, so tiny loops run here, in one go, without the cost of handing out work. There are up
     * to 4 pieces per thread: a thread that finishes early takes another piece, so one slow core (another program
     * may be using it) does not hold everyone up.
     */
    public static void parallelFor(int n, int smallest, Range body) {
        int pieces;
        ForkJoinPool workers;
        synchronized (Threads.class) {
            pieces = Math.min(4 * count, Math.max(1, n / Math.max(1, smallest)));
            if (count == 1) {
                pieces = 1;
            }
            workers = pool;
        }
        Thread current = Thread.currentThread();
        boolean insideWorker = current instanceof ForkJoinWorkerThread
            && ((ForkJoinWorkerThread) current).getPool() == workers;
        if (pieces <= 1 || insideWorker) {  // small, or already inside a worker: just run it
            body.run(0, n);
            return;
        }
        List<Future<?>> running = new ArrayList<>();
        for (int p = 0; p < pieces; p++) {
            int start = (int) ((long) n * p / pieces);
            int end = (int) ((long) n * (p + 1) / pieces);
            running.add(workers.submit(() -> body.run(start, end)));
        }
        try {
            for (Future<?> piece : running) {
                piece.get();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            throw cause instanceof RuntimeException ? (RuntimeException) cause : new IllegalStateException(cause);
        }
    }
}
