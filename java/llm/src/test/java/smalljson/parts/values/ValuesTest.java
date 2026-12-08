package smalljson.parts.values;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** The small classes: token numbers, positions, masks and angles know their layout and refuse wrong sizes. */
class ValuesTest {
    @Test
    void aGridKnowsItsSizeAndItsNumbers() {
        TokenIds ids = new TokenIds(new int[][] {{7, 8, 9}, {0, 5, 6}});
        assertEquals(2, ids.rows());
        assertEquals(3, ids.width());
        assertEquals(5, ids.at(1, 1));
        assertArrayEquals(new int[] {9, 6}, ids.lastColumn());
        assertArrayEquals(new int[] {7, 8, 9, 0, 5, 6}, ids.flat());
        assertEquals("token numbers [[7, 8, 9], [0, 5, 6]]", ids.toString());
        assertEquals(new TokenIds(new int[][] {{4}, {2}}), TokenIds.column(new int[] {4, 2}));
    }

    @Test
    void aGridNeverChanges() {
        int[][] rows = {{1, 2}, {3, 4}};
        TokenIds ids = new TokenIds(rows);
        rows[0][0] = 99;  // the array it was made from
        ids.toArray()[1][1] = 99;  // an array it handed out
        ids.flat()[0] = 99;
        assertEquals(new TokenIds(new int[][] {{1, 2}, {3, 4}}), ids);
    }

    @Test
    void tokenNumbersNeverEqualPositions() {
        int[][] rows = {{0, 1, 2}};
        assertEquals(new Positions(rows), new Positions(rows));
        assertEquals(new Positions(rows).hashCode(), new Positions(rows).hashCode());
        assertNotEquals(new TokenIds(rows), new Positions(rows));
    }

    @Test
    void positionsCountFromAStartAndGoOnByOne() {
        assertEquals(new Positions(new int[][] {{4, 5, 6}, {4, 5, 6}}), Positions.counting(2, 3, 4));
        Positions padded = new Positions(new int[][] {{0, 1, 2}, {0, 0, 1}});
        assertEquals(new Positions(new int[][] {{3}, {2}}), padded.next());
        assertEquals(new Positions(new int[][] {{4}, {3}}), padded.next().next());
    }

    @Test
    void gridsRefuseWhatTheyCannotHold() {
        assertThrows(IllegalArgumentException.class, () -> new TokenIds(new int[0][]));
        assertThrows(IllegalArgumentException.class, () -> new TokenIds(new int[][] {{}}));  // a row with no number
        assertThrows(IllegalArgumentException.class, () -> new TokenIds(new int[][] {{1, 2}, {3}}));  // ragged
        assertThrows(IllegalArgumentException.class, () -> new TokenIds(new int[][] {{1, -2}}));
        assertThrows(IllegalArgumentException.class, () -> new Positions(new int[][] {{-1}}));
    }

    @Test
    void theCausalMaskLetsATokenSeeItselfAndTheTokensBeforeIt() {
        boolean[][] rows = new CausalMask().rows(5, 3, 3);
        assertEquals(1, rows.length, "one mask for every row of the batch");
        assertArrayEquals(new boolean[] {true, false, false, true, true, false, true, true, true}, rows[0]);
        // 2 new tokens after 2 in the cache: the first new one sees 3 tokens, the second all 4
        assertArrayEquals(new boolean[] {true, true, true, false, true, true, true, true},
                          new CausalMask().rows(1, 2, 4)[0]);
        assertTrue(new CausalMask().allows(0, 1, 1, 3, 3));
        assertFalse(new CausalMask().allows(0, 1, 2, 3, 3), "a token looked ahead");
        assertEquals(new CausalMask(), new CausalMask());
        assertEquals(new CausalMask().hashCode(), new CausalMask().hashCode());
    }

    @Test
    void aPaddedMaskKeepsItsOwnFlagsPerRow() {
        boolean[][] flags = {{true, false, true, true}, {true, false, false, true}};
        PaddedMask mask = new PaddedMask(flags, 2);
        flags[0][1] = true;  // the mask copied its flags
        assertFalse(mask.allows(0, 0, 1));
        assertTrue(mask.allows(0, 1, 0));
        assertFalse(mask.allows(1, 1, 0));
        assertTrue(mask.allows(0, 1, 0, 2, 2), "the same answer through the question every mask answers");
        mask.rows(2, 2, 2)[0][1] = true;  // an array the mask handed out
        assertFalse(mask.allows(0, 0, 1), "the mask handed out its own flags");
        assertArrayEquals(new boolean[] {true, false, true, true}, mask.rows(2, 2, 2)[0]);
        assertThrows(IndexOutOfBoundsException.class, () -> mask.allows(0, 0, 2));  // inside the array, outside the row
        assertEquals(new PaddedMask(new boolean[][] {{true, false, true, true}, {true, false, false, true}}, 2), mask);
    }

    @Test
    void masksRefuseWrongSizesAndAQueryThatSeesNothing() {
        PaddedMask mask = new PaddedMask(new boolean[][] {{true, false, true, true}}, 2);
        assertThrows(IllegalArgumentException.class, () -> mask.rows(1, 2, 3));  // 3 keys, the mask has 2
        assertThrows(IllegalArgumentException.class, () -> mask.rows(1, 1, 2));  // 1 query, the mask has 2
        PaddedMask three = new PaddedMask(new boolean[3][4], 2);
        assertThrows(IllegalArgumentException.class, () -> three.rows(2, 2, 2));  // 3 rows of flags, a batch of 2
        assertThrows(IllegalArgumentException.class, () -> mask.rows(2, 2, 2));  // 1 row of flags is not for every row
        assertThrows(IllegalArgumentException.class, () -> new CausalMask().rows(1, 0, 3));
        assertThrows(IllegalArgumentException.class, () -> mask.allows(0, 0, 0, 2, 3));  // asked as if it had 3 keys
        assertThrows(IndexOutOfBoundsException.class, () -> mask.allows(1, 0, 0, 2, 2));  // it has one row
        assertThrows(IndexOutOfBoundsException.class, () -> new CausalMask().allows(0, 3, 0, 3, 3));
        assertThrows(IllegalArgumentException.class, () -> new CausalMask().allows(0, 0, 0, 3, 2));  // 3 queries, 2 keys
        assertThrows(IllegalArgumentException.class, () -> new CausalMask().rows(1, 3, 2));
        PaddedMask blind = new PaddedMask(new boolean[][] {{true, false, false, false}}, 2);
        assertThrows(IllegalArgumentException.class, () -> blind.rows(1, 2, 2));  // the second query sees nothing
        assertThrows(IllegalArgumentException.class, () -> new PaddedMask(new boolean[][] {{true, true, true}}, 2));
        assertThrows(IllegalArgumentException.class, () -> new PaddedMask(new boolean[0][], 2));
    }

    @Test
    void anglesKnowWhereATokensAnglesStart() {
        Angles angles = new Angles(new float[2 * 3 * 4], new float[2 * 3 * 4], 2, 3, 4);
        assertEquals(0, angles.at(0, 0));
        assertEquals((1 * 3 + 2) * 4, angles.at(1, 2));
        assertEquals(new Angles(new float[24], new float[24], 2, 3, 4), angles);
        assertNotEquals(new Angles(new float[24], new float[24], 3, 2, 4), angles);
        assertThrows(IllegalArgumentException.class, () -> new Angles(new float[24], new float[23], 2, 3, 4));
        assertThrows(IllegalArgumentException.class, () -> new Angles(new float[24], new float[24], 2, 3, 5));
        assertThrows(IllegalArgumentException.class, () -> new Angles(new float[24], new float[24], -2, -3, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> angles.at(0, 3));  // inside the table, outside the row
    }
}
