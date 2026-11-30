/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

import com.carrotsearch.randomizedtesting.annotations.ParametersFactory;

import org.elasticsearch.common.util.CollectionUtils;
import org.junit.BeforeClass;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;

/**
 * Checks the scaled int8 kernels against a scalar computation in double precision. Dot product kernels return the
 * sum over the raw bytes, so the expected value is computed without the factor. Square distance kernels take it.
 */
public class SimdVecLibraryScaledInt8Tests extends SimdVecLibraryTests {

    private static final double RELATIVE_TOLERANCE = 1e-5;

    public SimdVecLibraryScaledInt8Tests(SimdVecLibrary.SimilarityFunction function, int size) {
        super(function, size);
    }

    @ParametersFactory
    public static Iterable<Object[]> parametersFactory() {
        List<Object[]> parameters = CollectionUtils.iterableAsArrayList(SimdVecLibraryTests.parametersFactory());
        parameters.removeIf(parameter -> parameter[0] == SimdVecLibrary.SimilarityFunction.COSINE);
        return parameters;
    }

    @BeforeClass
    public static void beforeClass() {
        SimdVecLibraryTests.setup();
    }

    public void testSingleVector() {
        assumeTrue(notSupportedMsg(), supported());
        final int dimensions = size;
        final int numberOfVectors = randomIntBetween(2, 50);
        byte[][] documents = randomDocuments(numberOfVectors, dimensions);
        float[] factors = randomFactors(numberOfVectors);
        float[] query = randomQuery(dimensions);

        MemorySegment documentsSegment = copyDocuments(documents, dimensions);
        MemorySegment querySegment = copyQuery(query);

        for (int ord = 0; ord < numberOfVectors; ord++) {
            MemorySegment documentSegment = documentsSegment.asSlice((long) ord * dimensions, dimensions);
            float actual = switch (function) {
                case DOT_PRODUCT -> getVectorDistance().dotProductDSI8QF32(documentSegment, querySegment, dimensions);
                case SQUARE_DISTANCE -> getVectorDistance().squareDistanceDSI8QF32(documentSegment, querySegment, factors[ord], dimensions);
                case COSINE -> throw new AssertionError("cosine is not used on scaled int8");
            };
            assertExpected(documents[ord], factors[ord], query, actual);
        }
    }

    public void testBulkSparse() {
        assumeTrue(notSupportedMsg(), supported());
        final int dimensions = size;
        final int numberOfVectors = randomIntBetween(1, 50);
        byte[][] documents = randomDocuments(numberOfVectors, dimensions);
        float[] factors = randomFactors(numberOfVectors);
        float[] query = randomQuery(dimensions);

        MemorySegment documentsSegment = copyDocuments(documents, dimensions);
        MemorySegment querySegment = copyQuery(query);
        MemorySegment addressesSegment = arena.allocate((long) numberOfVectors * Long.BYTES, Long.BYTES);
        MemorySegment factorsSegment = arena.allocate((long) numberOfVectors * Float.BYTES, Long.BYTES);
        MemorySegment scoresSegment = arena.allocate((long) numberOfVectors * Float.BYTES, Long.BYTES);
        for (int ord = 0; ord < numberOfVectors; ord++) {
            addressesSegment.setAtIndex(ValueLayout.JAVA_LONG, ord, documentsSegment.address() + (long) ord * dimensions);
            factorsSegment.setAtIndex(ValueLayout.JAVA_FLOAT, ord, factors[ord]);
        }

        switch (function) {
            case DOT_PRODUCT -> getVectorDistance().dotProductDSI8QF32BulkSparse(
                addressesSegment,
                querySegment,
                dimensions,
                numberOfVectors,
                scoresSegment
            );
            case SQUARE_DISTANCE -> getVectorDistance().squareDistanceDSI8QF32BulkSparse(
                addressesSegment,
                querySegment,
                factorsSegment,
                dimensions,
                numberOfVectors,
                scoresSegment
            );
            case COSINE -> throw new AssertionError("cosine is not used on scaled int8");
        }

        for (int ord = 0; ord < numberOfVectors; ord++) {
            assertExpected(documents[ord], factors[ord], query, scoresSegment.getAtIndex(ValueLayout.JAVA_FLOAT, ord));
        }
    }

    private void assertExpected(byte[] document, float factor, float[] query, float actual) {
        double expected = 0;
        double sumOfMagnitudes = 0;
        for (int i = 0; i < document.length; i++) {
            double term = switch (function) {
                case DOT_PRODUCT -> (double) document[i] * query[i];
                case SQUARE_DISTANCE -> {
                    double difference = query[i] - (double) factor * document[i];
                    yield difference * difference;
                }
                case COSINE -> throw new AssertionError("cosine is not used on scaled int8");
            };
            expected += term;
            sumOfMagnitudes += Math.abs(term);
        }
        float delta = (float) (sumOfMagnitudes * RELATIVE_TOLERANCE) + 1e-6f;
        assertEquals((float) expected, actual, delta);
    }

    private static byte[][] randomDocuments(int numberOfVectors, int dimensions) {
        byte[][] documents = new byte[numberOfVectors][dimensions];
        for (byte[] document : documents) {
            for (int i = 0; i < dimensions; i++) {
                document[i] = (byte) randomIntBetween(-127, 127);
            }
        }
        return documents;
    }

    private static float[] randomFactors(int numberOfVectors) {
        float[] factors = new float[numberOfVectors];
        for (int ord = 0; ord < numberOfVectors; ord++) {
            factors[ord] = randomFloatBetween(0.0001f, 0.1f, true);
        }
        return factors;
    }

    private static float[] randomQuery(int dimensions) {
        float[] query = new float[dimensions];
        for (int i = 0; i < dimensions; i++) {
            query[i] = randomFloatBetween(-1f, 1f, true);
        }
        return query;
    }

    private MemorySegment copyDocuments(byte[][] documents, int dimensions) {
        MemorySegment segment = arena.allocate((long) documents.length * dimensions, Long.BYTES);
        for (int ord = 0; ord < documents.length; ord++) {
            MemorySegment.copy(documents[ord], 0, segment, ValueLayout.JAVA_BYTE, (long) ord * dimensions, dimensions);
        }
        return segment;
    }

    private MemorySegment copyQuery(float[] query) {
        MemorySegment segment = arena.allocate((long) query.length * Float.BYTES, Long.BYTES);
        MemorySegment.copy(query, 0, segment, ValueLayout.JAVA_FLOAT, 0L, query.length);
        return segment;
    }
}
