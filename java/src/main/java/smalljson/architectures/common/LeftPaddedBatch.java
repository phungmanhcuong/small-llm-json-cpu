package smalljson.architectures.common;

import java.util.List;

/**
 * Prompts of different lengths, padded on the left so that every row ends at the same place, where the next token
 * goes (Python: LeftPaddedBatch in architectures/common/backbone.py). {@code real} marks the real tokens;
 * {@code positions} count only real tokens, so padding does not move them. Two prompts, [7, 8, 9] and [5, 6], with
 * pad 0:
 *
 * <pre>
 *   ids        [[7, 8, 9], [0, 5, 6]]
 *   real       [[T, T, T], [F, T, T]]
 *   positions  [[0, 1, 2], [0, 0, 1]]   (the padding gets 0 too; the mask stops anyone looking at it)
 * </pre>
 *
 * {@code positions} always holds the positions of the tokens that go in next: the whole prompt at first, then,
 * after each {@link #nextStep}, one new position per row.
 */
public final class LeftPaddedBatch {
    public final int[][] ids;
    public int[][] positions;
    private boolean[][] real;

    public LeftPaddedBatch(List<int[]> prompts, int padId) {
        if (prompts.isEmpty() || prompts.stream().anyMatch(prompt -> prompt.length == 0)) {
            throw new IllegalArgumentException("give at least one prompt, and at least one token in every prompt");
        }
        int width = prompts.stream().mapToInt(prompt -> prompt.length).max().getAsInt();
        ids = new int[prompts.size()][width];
        real = new boolean[prompts.size()][width];
        positions = new int[prompts.size()][width];
        for (int row = 0; row < prompts.size(); row++) {
            int[] prompt = prompts.get(row);
            java.util.Arrays.fill(ids[row], padId);
            System.arraycopy(prompt, 0, ids[row], width - prompt.length, prompt.length);
            int count = 0;
            for (int t = 0; t < width; t++) {
                real[row][t] = t >= width - prompt.length;
                count += real[row][t] ? 1 : 0;
                positions[row][t] = Math.max(count - 1, 0);
            }
        }
    }

    /**
     * What each token may look at in the first step, one mask per row ((width x width), true = may look). A token
     * sees the real tokens up to itself. A padding token sees only itself, because a line with nothing to look at
     * would give NaN ("not a number") in the softmax.
     */
    public boolean[][] firstMask() {
        int width = ids[0].length;
        boolean[][] mask = new boolean[ids.length][width * width];
        for (int row = 0; row < ids.length; row++) {
            for (int t = 0; t < width; t++) {
                for (int s = 0; s < width; s++) {
                    mask[row][t * width + s] = (s <= t && real[row][s]) || s == t;
                }
            }
        }
        return mask;
    }

    /**
     * After one new token per row: it is real, and its position is one past the row's last position. Updates
     * {@link #positions} and returns the mask for the step: one line per row, (1 x tokens so far): the newest token
     * may look at every real token so far, and at itself.
     */
    public boolean[][] nextStep() {
        boolean[][] longer = new boolean[real.length][];
        for (int row = 0; row < real.length; row++) {
            longer[row] = java.util.Arrays.copyOf(real[row], real[row].length + 1);
            longer[row][real[row].length] = true;
            positions[row] = new int[] {positions[row][positions[row].length - 1] + 1};
        }
        real = longer;
        boolean[][] mask = new boolean[real.length][];
        for (int row = 0; row < real.length; row++) {
            mask[row] = real[row].clone();
        }
        return mask;
    }
}
