package smalljson.weights;

import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import smalljson.math.numbers.BFloat16;

/**
 * One tensor as a safetensors file stores it: its number type ("F32", "BF16", "I64", ...), its shape, and its
 * bytes (little-endian, one number after another, last index fastest).
 */
public final class StoredTensor {
    /** The bytes per number of each number type of the format. */
    public static final Map<String, Integer> SIZES = Map.ofEntries(
        Map.entry("F64", 8), Map.entry("F32", 4), Map.entry("F16", 2), Map.entry("BF16", 2), Map.entry("I64", 8),
        Map.entry("I32", 4), Map.entry("I16", 2), Map.entry("I8", 1), Map.entry("U64", 8), Map.entry("U32", 4),
        Map.entry("U16", 2), Map.entry("U8", 1), Map.entry("BOOL", 1));

    private final String dtype;
    private final int[] shape;
    private final byte[] bytes;

    public StoredTensor(String dtype, int[] shape, byte[] bytes) {
        if (!SIZES.containsKey(dtype)) {
            throw new IllegalArgumentException("numbers of type " + dtype + " cannot be stored in a safetensors file");
        }
        if ((long) count(shape) * SIZES.get(dtype) != bytes.length) {
            throw new IllegalArgumentException("the shape " + Arrays.toString(shape) + " does not fit the bytes");
        }
        this.dtype = dtype;
        this.shape = shape.clone();
        this.bytes = bytes;
    }

    /** 32-bit floats. */
    public static StoredTensor ofFloats(int[] shape, float[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asFloatBuffer().put(values);
        return new StoredTensor("F32", shape, buffer.array());
    }

    /** The same numbers in 16 bits (bfloat16), rounded to the nearest, as PyTorch rounds them. */
    public static StoredTensor ofBfloat16(int[] shape, float[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(2 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) {
            buffer.putShort((short) BFloat16.fromFloat(value));
        }
        return new StoredTensor("BF16", shape, buffer.array());
    }

    /**
     * A tensor of any number type from plain numbers: Double (or any Number) for floats, Long or BigInteger for
     * whole numbers, Boolean for BOOL. Each must fit its type.
     */
    public static StoredTensor of(String dtype, int[] shape, List<?> values) {
        ByteBuffer buffer = ByteBuffer.allocate(SIZES.getOrDefault(dtype, 0) * values.size())
            .order(ByteOrder.LITTLE_ENDIAN);
        for (Object value : values) {
            switch (dtype) {
                case "F64":
                    buffer.putDouble(((Number) value).doubleValue());
                    break;
                case "F32":
                    buffer.putFloat(((Number) value).floatValue());
                    break;
                case "BF16":
                    buffer.putShort((short) BFloat16.fromFloat(((Number) value).floatValue()));
                    break;
                case "BOOL":
                    buffer.put((byte) ((Boolean) value ? 1 : 0));
                    break;
                case "F16":
                    throw new IllegalArgumentException("writing 16-bit F16 numbers is not supported");
                default:  // whole numbers: the lowest bytes of the number
                    long whole = value instanceof BigInteger ? ((BigInteger) value).longValue() : (Long) value;
                    for (int b = 0; b < SIZES.get(dtype); b++) {
                        buffer.put((byte) (whole >>> (8 * b)));
                    }
            }
        }
        return new StoredTensor(dtype, shape, buffer.array());
    }

    public String dtype() {
        return dtype;
    }

    public int[] shape() {
        return shape.clone();
    }

    /** The stored bytes themselves (not a copy). */
    public byte[] bytes() {
        return bytes;
    }

    /** How many numbers a shape holds; a shape () holds one. */
    public static int count(int[] shape) {
        long count = 1;
        for (int size : shape) {
            count *= size;
        }
        return Math.toIntExact(count);
    }

    public int size() {
        return count(shape);
    }

    /** The numbers as 32-bit floats, as NumPy's {@code np.asarray(values, dtype=np.float32)} gives them. */
    public float[] toFloats() {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[] floats = new float[size()];
        for (int i = 0; i < floats.length; i++) {
            switch (dtype) {
                case "F64":
                    floats[i] = (float) buffer.getDouble();
                    break;
                case "F32":
                    floats[i] = buffer.getFloat();
                    break;
                case "F16":
                    floats[i] = halfToFloat(buffer.getShort() & 0xFFFF);
                    break;
                case "BF16":
                    floats[i] = BFloat16.toFloat(buffer.getShort());
                    break;
                case "U64":
                    floats[i] = unsigned(buffer.getLong()).floatValue();
                    break;
                default:
                    floats[i] = (float) wholeNumber(buffer);
            }
        }
        return floats;
    }

    /**
     * The numbers in their own type, for checks: Double for floats (exact), Long for whole numbers (BigInteger for
     * a U64 above the largest Long), Boolean for BOOL.
     */
    public List<Object> values() {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        List<Object> values = new ArrayList<>();
        for (int i = 0; i < size(); i++) {
            switch (dtype) {
                case "F64":
                    values.add(buffer.getDouble());
                    break;
                case "F32":
                    values.add((double) buffer.getFloat());
                    break;
                case "F16":
                    values.add((double) halfToFloat(buffer.getShort() & 0xFFFF));
                    break;
                case "BF16":
                    values.add((double) BFloat16.toFloat(buffer.getShort()));
                    break;
                case "BOOL":
                    values.add(buffer.get() != 0);
                    break;
                case "U64": {
                    BigInteger value = unsigned(buffer.getLong());
                    values.add(value.bitLength() < 64 ? (Object) value.longValue() : value);
                    break;
                }
                default:
                    values.add(wholeNumber(buffer));
            }
        }
        return values;
    }

    /** One whole number of a type up to 32 bits wide, or I64. */
    private long wholeNumber(ByteBuffer buffer) {
        switch (dtype) {
            case "I64":
                return buffer.getLong();
            case "I32":
                return buffer.getInt();
            case "I16":
                return buffer.getShort();
            case "I8":
                return buffer.get();
            case "U32":
                return buffer.getInt() & 0xFFFFFFFFL;
            case "U16":
                return buffer.getShort() & 0xFFFF;
            case "U8":
            case "BOOL":
                return buffer.get() & 0xFF;
            default:
                throw new IllegalStateException(dtype);
        }
    }

    private static BigInteger unsigned(long bits) {
        BigInteger value = BigInteger.valueOf(bits & Long.MAX_VALUE);
        return bits < 0 ? value.setBit(63) : value;
    }

    /** A 16-bit IEEE float (F16) as a 32-bit float. Exact. */
    static float halfToFloat(int half) {
        int sign = half >>> 15;
        int exponent = (half >>> 10) & 0x1F;
        int fraction = half & 0x3FF;
        if (exponent == 31) {  // infinity or NaN: keep the fraction bits, as NumPy does
            return Float.intBitsToFloat((sign << 31) | 0x7F800000 | (fraction << 13));
        }
        if (exponent == 0) {  // zero or a number too small for the normal form: fraction x 2^-24
            float value = fraction * 0x1p-24f;
            return sign == 1 ? -value : value;
        }
        return Float.intBitsToFloat((sign << 31) | ((exponent + 112) << 23) | (fraction << 13));
    }
}
