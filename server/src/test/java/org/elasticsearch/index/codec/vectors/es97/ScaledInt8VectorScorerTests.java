/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.es97;

import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.test.ESTestCase;

import java.io.IOException;

public class ScaledInt8VectorScorerTests extends ESTestCase {

    public void testScoresMatchDecodedVectors() throws IOException {
        int dimensions = randomIntBetween(1, 300);
        int numberOfVectors = randomIntBetween(1, 50);
        InMemoryScaledInt8VectorValues values = randomValues(numberOfVectors, dimensions);
        float[] query = randomVector(dimensions);

        for (VectorSimilarityFunction similarityFunction : VectorSimilarityFunction.values()) {
            RandomVectorScorer scorer = new ScaledInt8VectorScorer(similarityFunction, values, query);
            for (int ord = 0; ord < numberOfVectors; ord++) {
                float expected = similarityFunction.compare(query, values.vectorValue(ord));
                float delta = Math.max(1f, Math.abs(expected)) * 1e-4f;
                assertEquals(similarityFunction + " ord " + ord, expected, scorer.score(ord), delta);
            }
        }
    }

    public void testIdenticalVectorHasNoEuclideanDistance() throws IOException {
        int dimensions = randomIntBetween(1, 300);
        InMemoryScaledInt8VectorValues values = randomValues(1, dimensions);
        float[] query = values.vectorValue(0);

        RandomVectorScorer scorer = new ScaledInt8VectorScorer(VectorSimilarityFunction.EUCLIDEAN, values, query);
        assertEquals(1f, scorer.score(0), 0f);
    }

    public void testRejectsQueryWithWrongDimension() {
        int dimensions = randomIntBetween(2, 300);
        InMemoryScaledInt8VectorValues values = randomValues(1, dimensions);
        float[] query = randomVector(dimensions - 1);

        IllegalArgumentException exception = expectThrows(
            IllegalArgumentException.class,
            () -> new ScaledInt8VectorScorer(VectorSimilarityFunction.DOT_PRODUCT, values, query)
        );
        assertEquals(
            "vector query dimension: " + (dimensions - 1) + " differs from field dimension: " + dimensions,
            exception.getMessage()
        );
    }

    private static InMemoryScaledInt8VectorValues randomValues(int numberOfVectors, int dimensions) {
        byte[][] quantizedVectors = new byte[numberOfVectors][dimensions];
        float[] scales = new float[numberOfVectors];
        for (int ord = 0; ord < numberOfVectors; ord++) {
            scales[ord] = ScaledInt8.encode(randomVector(dimensions), quantizedVectors[ord]);
        }
        return new InMemoryScaledInt8VectorValues(quantizedVectors, scales, dimensions);
    }

    private static float[] randomVector(int dimensions) {
        float[] vector = new float[dimensions];
        for (int i = 0; i < dimensions; i++) {
            vector[i] = randomFloatBetween(-1f, 1f, true);
        }
        return vector;
    }

    /**
     * Holds already encoded vectors on heap, so the scorer can be tested without writing a segment.
     */
    private static class InMemoryScaledInt8VectorValues extends ScaledInt8VectorValues {
        private final byte[][] quantizedVectors;
        private final float[] scales;
        private final int dimensions;

        InMemoryScaledInt8VectorValues(byte[][] quantizedVectors, float[] scales, int dimensions) {
            this.quantizedVectors = quantizedVectors;
            this.scales = scales;
            this.dimensions = dimensions;
        }

        @Override
        public byte[] quantizedVectorBytes(int targetOrd) {
            return quantizedVectors[targetOrd];
        }

        @Override
        public float scale(int targetOrd) {
            return scales[targetOrd];
        }

        @Override
        public float[] vectorValue(int ord) {
            float[] decoded = new float[dimensions];
            ScaledInt8.decode(quantizedVectors[ord], scales[ord], decoded);
            return decoded;
        }

        @Override
        public int dimension() {
            return dimensions;
        }

        @Override
        public int size() {
            return quantizedVectors.length;
        }

        @Override
        public InMemoryScaledInt8VectorValues copy() {
            return this;
        }
    }
}
