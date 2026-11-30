/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors;

import org.elasticsearch.test.ESTestCase;

import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.lessThanOrEqualTo;

public class ScaledInt8Tests extends ESTestCase {

    public void testKnownVector() {
        float[] vector = { 1f, -1f, 0.5f, 0f, 0.004f, -0.003f };
        byte[] quantized = new byte[vector.length];
        float scale = ScaledInt8.encode(vector, quantized);

        assertThat(scale, equalTo(1f));
        assertArrayEquals(new byte[] { 127, -127, 64, 0, 1, 0 }, quantized);

        float[] decoded = new float[vector.length];
        ScaledInt8.decode(quantized, scale, decoded);
        assertArrayEquals(new float[] { 1f, -1f, 64 / 127f, 0f, 1 / 127f, 0f }, decoded, 0f);
    }

    public void testScaleIsTheLargestMagnitude() {
        assertThat(ScaledInt8.scaleOf(new float[] { 0.25f, -448f, 3f }), equalTo(448f));
        assertThat(ScaledInt8.scaleOf(new float[] { 5f, 6f, -7f, 8f }, 1, 2), equalTo(7f));
        assertThat(ScaledInt8.truncate(new float[] { 0.25f, -448f, 3f })[1], equalTo(-448f));
    }

    public void testZeroVector() {
        float[] vector = new float[randomIntBetween(1, 64)];
        byte[] quantized = new byte[vector.length];
        for (int i = 0; i < quantized.length; i++) {
            quantized[i] = randomByteBetween((byte) 1, (byte) 100);
        }

        float scale = ScaledInt8.encode(vector, quantized);

        assertThat(scale, equalTo(0f));
        assertArrayEquals(new byte[vector.length], quantized);
        assertArrayEquals(vector, ScaledInt8.truncate(vector), 0f);
    }

    public void testLargestMagnitudeUsesTheFullRange() {
        float[] vector = randomVector(randomIntBetween(2, 256), randomFrom(1e-6f, 1f, 1e6f));
        int indexOfLargest = 0;
        for (int i = 1; i < vector.length; i++) {
            if (Math.abs(vector[i]) > Math.abs(vector[indexOfLargest])) {
                indexOfLargest = i;
            }
        }
        byte[] quantized = new byte[vector.length];
        float scale = ScaledInt8.encode(vector, quantized);

        assertThat(Math.abs(quantized[indexOfLargest]), equalTo(ScaledInt8.MAX_QUANTIZED_VALUE));
        assertThat(ScaledInt8.decode(quantized[indexOfLargest], scale), equalTo(vector[indexOfLargest]));
        for (byte value : quantized) {
            assertThat(Math.abs(value), lessThanOrEqualTo(ScaledInt8.MAX_QUANTIZED_VALUE));
        }
    }

    public void testRoundTripErrorIsAtMostHalfAStep() {
        for (int iteration = 0; iteration < 100; iteration++) {
            float[] vector = randomVector(randomIntBetween(1, 512), randomFrom(1e-6f, 1e-2f, 1f, 448f, 1e6f));
            byte[] quantized = new byte[vector.length];
            float scale = ScaledInt8.encode(vector, quantized);
            float[] decoded = new float[vector.length];
            ScaledInt8.decode(quantized, scale, decoded);

            double step = (double) scale / ScaledInt8.MAX_QUANTIZED_VALUE;
            double largestAllowedError = step * 0.5 * 1.0001;
            for (int i = 0; i < vector.length; i++) {
                assertThat("dimension " + i, (double) decoded[i], closeTo(vector[i], largestAllowedError));
                assertThat(ScaledInt8.decode(quantized[i], scale), equalTo(decoded[i]));
            }
        }
    }

    public void testEncodingADecodedVectorChangesNothing() {
        for (int iteration = 0; iteration < 100; iteration++) {
            float[] vector = randomVector(randomIntBetween(1, 512), randomFrom(1e-6f, 1e-2f, 1f, 448f, 1e6f));
            byte[] quantized = new byte[vector.length];
            float scale = ScaledInt8.encode(vector, quantized);
            float[] decoded = new float[vector.length];
            ScaledInt8.decode(quantized, scale, decoded);

            byte[] quantizedAgain = new byte[vector.length];
            float scaleAgain = ScaledInt8.encode(decoded, quantizedAgain);

            assertThat(scaleAgain, equalTo(scale));
            assertArrayEquals(quantized, quantizedAgain);
            assertArrayEquals(decoded, ScaledInt8.truncate(decoded), 0f);
        }
    }

    public void testOffsets() {
        int vectorOffset = randomIntBetween(0, 5);
        int quantizedOffset = randomIntBetween(0, 5);
        int length = randomIntBetween(1, 100);
        float[] source = randomVector(vectorOffset + length + 3, 1f);
        float[] expectedSlice = new float[length];
        System.arraycopy(source, vectorOffset, expectedSlice, 0, length);
        byte[] expectedQuantized = new byte[length];
        float expectedScale = ScaledInt8.encode(expectedSlice, expectedQuantized);

        byte[] quantized = new byte[quantizedOffset + length + 3];
        float scale = ScaledInt8.encode(source, vectorOffset, quantized, quantizedOffset, length);

        assertThat(scale, equalTo(expectedScale));
        for (int i = 0; i < quantized.length; i++) {
            boolean insideSlice = i >= quantizedOffset && i < quantizedOffset + length;
            assertThat("byte " + i, quantized[i], equalTo(insideSlice ? expectedQuantized[i - quantizedOffset] : (byte) 0));
        }

        float[] decoded = new float[vectorOffset + length + 3];
        ScaledInt8.decode(quantized, quantizedOffset, scale, decoded, vectorOffset, length);
        float[] expectedDecoded = ScaledInt8.truncate(expectedSlice);
        for (int i = 0; i < decoded.length; i++) {
            boolean insideSlice = i >= vectorOffset && i < vectorOffset + length;
            assertThat("value " + i, decoded[i], equalTo(insideSlice ? expectedDecoded[i - vectorOffset] : 0f));
        }
    }

    private static float[] randomVector(int dimensions, float magnitude) {
        float[] vector = new float[dimensions];
        for (int i = 0; i < dimensions; i++) {
            vector[i] = randomFloatBetween(-magnitude, magnitude, true);
        }
        return vector;
    }
}
