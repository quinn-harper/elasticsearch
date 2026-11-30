/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors;

/**
 * Conversions between float vectors and the encoding used to store {@code scaled_int8} dense vectors.
 * A vector is stored as one signed byte per dimension plus one float scale for the whole vector. The scale is the
 * largest magnitude in the vector, so every vector uses the full int8 range whatever its own magnitude is. A stored
 * byte {@code q} decodes to {@code scale * (q / 127)}.
 * <p>
 * The value with the largest magnitude is stored as plus or minus {@link #MAX_QUANTIZED_VALUE} and decodes to exactly
 * plus or minus the scale. Encoding a decoded vector therefore finds the same scale and the same bytes, which keeps
 * a vector stable when it is read from an index and indexed again, as synthetic source and recovery do. Scales in the
 * subnormal float range are the exception, since they do not have the precision for this to hold.
 */
public final class ScaledInt8 {

    public static final int BYTES_PER_DIMENSION = Byte.BYTES;

    public static final int SCALE_BYTES = Float.BYTES;

    public static final int MAX_QUANTIZED_VALUE = 127;

    private static final float[] FRACTIONS = buildFractions();

    private static float[] buildFractions() {
        float[] fractions = new float[2 * MAX_QUANTIZED_VALUE + 2];
        for (int quantized = Byte.MIN_VALUE; quantized <= Byte.MAX_VALUE; quantized++) {
            fractions[quantized - Byte.MIN_VALUE] = quantized / (float) MAX_QUANTIZED_VALUE;
        }
        return fractions;
    }

    /**
     * Returns the scale that {@link #encode(float[], byte[])} uses for all of {@code vector}.
     */
    public static float scaleOf(float[] vector) {
        return scaleOf(vector, 0, vector.length);
    }

    /**
     * Returns the scale that {@link #encode(float[], int, byte[], int, int)} uses for the same slice of {@code vector}:
     * the largest magnitude in it.
     */
    public static float scaleOf(float[] vector, int vectorOffset, int length) {
        float largestMagnitude = 0f;
        for (int i = 0; i < length; i++) {
            largestMagnitude = Math.max(largestMagnitude, Math.abs(vector[vectorOffset + i]));
        }
        return largestMagnitude;
    }

    /**
     * Encodes all of {@code vector} into {@code quantized} and returns the scale needed to decode it.
     */
    public static float encode(float[] vector, byte[] quantized) {
        return encode(vector, 0, quantized, 0, vector.length);
    }

    /**
     * Encodes {@code length} values of {@code vector}, starting at {@code vectorOffset}, into {@code quantized}
     * starting at {@code quantizedOffset}.
     *
     * @return the scale needed to decode the values. It is zero when every value is zero.
     */
    public static float encode(float[] vector, int vectorOffset, byte[] quantized, int quantizedOffset, int length) {
        float scale = scaleOf(vector, vectorOffset, length);
        if (scale == 0f) {
            for (int i = 0; i < length; i++) {
                quantized[quantizedOffset + i] = 0;
            }
            return 0f;
        }
        for (int i = 0; i < length; i++) {
            int rounded = Math.round(vector[vectorOffset + i] / scale * MAX_QUANTIZED_VALUE);
            quantized[quantizedOffset + i] = (byte) Math.clamp(rounded, -MAX_QUANTIZED_VALUE, MAX_QUANTIZED_VALUE);
        }
        return scale;
    }

    /**
     * Decodes a single stored value.
     */
    public static float decode(byte quantized, float scale) {
        return scale * FRACTIONS[quantized - Byte.MIN_VALUE];
    }

    /**
     * Decodes {@code vector.length} values from the start of {@code quantized} into {@code vector}.
     */
    public static void decode(byte[] quantized, float scale, float[] vector) {
        decode(quantized, 0, scale, vector, 0, vector.length);
    }

    /**
     * Decodes {@code length} values of {@code quantized}, starting at {@code quantizedOffset}, into {@code vector}
     * starting at {@code vectorOffset}.
     */
    public static void decode(byte[] quantized, int quantizedOffset, float scale, float[] vector, int vectorOffset, int length) {
        for (int i = 0; i < length; i++) {
            vector[vectorOffset + i] = scale * FRACTIONS[quantized[quantizedOffset + i] - Byte.MIN_VALUE];
        }
    }

    /**
     * Returns {@code vector} as it reads back after being stored: encoded and decoded again.
     */
    public static float[] truncate(float[] vector) {
        byte[] quantized = new byte[vector.length];
        float scale = encode(vector, quantized);
        float[] truncated = new float[vector.length];
        decode(quantized, scale, truncated);
        return truncated;
    }

    private ScaledInt8() {}
}
