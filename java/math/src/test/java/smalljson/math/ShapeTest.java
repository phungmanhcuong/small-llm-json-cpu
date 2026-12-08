package smalljson.math;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

/** Shape: sizes, counting, changing one axis, broadcasting; a shape never changes. */
class ShapeTest {
    @Test
    void aShapeKnowsItsSizesAndHowManyNumbersItHolds() {
        Shape shape = Shape.of(8, 12, 576);
        assertEquals(3, shape.rank());
        assertEquals(8, shape.dim(0));
        assertEquals(576, shape.dim(-1));
        assertEquals(12, shape.dim(-2));
        assertEquals(576, shape.last());
        assertEquals(8 * 12 * 576, shape.count());
        assertEquals("(8, 12, 576)", shape.toString());
        assertEquals(1, Shape.of().count(), "a shape () holds one number");
        assertEquals(1, Shape.of().last());
        assertEquals(0, Shape.of(3, 0).count());
    }

    @Test
    void withWithoutAndThenReturnNewShapes() {
        Shape shape = Shape.of(8, 12, 576);
        assertEquals(Shape.of(8, 12, 49152), shape.with(-1, 49152));
        assertEquals(Shape.of(8, 576), shape.without(1));
        assertEquals(Shape.of(8, 12, 576, 2), shape.then(2));
        assertEquals(Shape.of(8, 12, 576), shape, "an operation changed its shape");
        assertNotEquals(Shape.of(8, 12), shape);
    }

    @Test
    void theArraysGoingInAndOutAreCopies() {
        int[] sizes = {2, 3};
        Shape shape = Shape.of(sizes);
        sizes[0] = 99;
        shape.sizes()[1] = 99;
        assertArrayEquals(new int[] {2, 3}, shape.sizes());
    }

    @Test
    void broadcastLinesShapesUpFromTheRight() {
        assertEquals(Shape.of(8, 576), Shape.of(8, 576).broadcast(Shape.of(576)));
        assertEquals(Shape.of(8, 576), Shape.of(8, 1).broadcast(Shape.of(1, 576)));
        assertEquals(Shape.of(4), Shape.of().broadcast(Shape.of(4)));
        assertThrows(IllegalArgumentException.class, () -> Shape.of(8, 576).broadcast(Shape.of(8)));
    }

    @Test
    void wrongSizesAndAxesAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> Shape.of(2, -1));
        assertThrows(IndexOutOfBoundsException.class, () -> Shape.of(2, 3).dim(2));
        assertThrows(IndexOutOfBoundsException.class, () -> Shape.of(2, 3).dim(-3));
        assertThrows(IndexOutOfBoundsException.class, () -> Shape.of().with(-1, 4));
        assertEquals(Shape.of(2, 4, 3), Tensor.zeros(2, 3, 4).transpose(-2, -1).shape(), "negative axes, as in Shape");
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.zeros(2, 3).transpose(0, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> new Tensor(new float[] {5f}, 1).sum(-2, false));
        assertThrows(ArithmeticException.class, () -> Shape.of(65536, 65536, 65536, 65536));  // wraps a 64-bit count
        assertThrows(ArithmeticException.class, () -> Shape.of(1 << 20, 1 << 20));  // more than an array can hold
    }
}
