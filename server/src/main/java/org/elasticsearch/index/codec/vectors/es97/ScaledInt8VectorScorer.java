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
import org.apache.lucene.util.VectorUtil;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.elasticsearch.simdvec.ESVectorUtil;

import java.io.IOException;

/**
 * Scores a float query against scaled int8 vectors without decoding them to floats first. A stored vector equals
 * {@code scale / 127 * quantized}, so its dot product with the query is the float-by-int8 dot product multiplied by
 * that factor. Decoding every vector to a float array before scoring is the main cost of the generic scorer for this
 * encoding.
 */
public final class ScaledInt8VectorScorer extends RandomVectorScorer.AbstractRandomVectorScorer {

    private static final float SQUARE_DISTANCE_CANCELLATION_GUARD = 1.0f / 4096.0f;

    private final ScaledInt8VectorValues values;
    private final VectorSimilarityFunction similarityFunction;
    private final float[] query;
    private final float querySquaredMagnitude;

    /**
     * @param similarityFunction the similarity to score with
     * @param values the vectors to score against. The scorer reads from them, so they must not be shared with another reader
     * @param query the query vector, with the same number of dimensions as the values
     */
    public ScaledInt8VectorScorer(VectorSimilarityFunction similarityFunction, ScaledInt8VectorValues values, float[] query) {
        super(values);
        if (query.length != values.dimension()) {
            throw new IllegalArgumentException(
                "vector query dimension: " + query.length + " differs from field dimension: " + values.dimension()
            );
        }
        this.values = values;
        this.similarityFunction = similarityFunction;
        this.query = query;
        this.querySquaredMagnitude = ESVectorUtil.dotProduct(query, query);
    }

    @Override
    public float score(int node) throws IOException {
        byte[] quantized = values.quantizedVectorBytes(node);
        float queryDotQuantized = ESVectorUtil.ipFloatByte(query, quantized);
        return switch (similarityFunction) {
            case DOT_PRODUCT -> VectorUtil.normalizeToUnitInterval(values.factor(node) * queryDotQuantized);
            case MAXIMUM_INNER_PRODUCT -> VectorUtil.scaleMaxInnerProductScore(values.factor(node) * queryDotQuantized);
            case COSINE -> {
                float quantizedSquaredMagnitude = ESVectorUtil.dotProduct(quantized, quantized);
                double magnitudes = Math.sqrt((double) querySquaredMagnitude * (double) quantizedSquaredMagnitude);
                yield VectorUtil.normalizeToUnitInterval((float) (queryDotQuantized / magnitudes));
            }
            case EUCLIDEAN -> VectorUtil.normalizeDistanceToUnitInterval(squareDistance(node, quantized, queryDotQuantized));
        };
    }

    private float squareDistance(int node, byte[] quantized, float queryDotQuantized) throws IOException {
        float factor = values.factor(node);
        float vectorSquaredMagnitude = factor * factor * ESVectorUtil.dotProduct(quantized, quantized);
        float squaredMagnitudes = querySquaredMagnitude + vectorSquaredMagnitude;
        float squareDistance = squaredMagnitudes - 2 * factor * queryDotQuantized;
        if (squareDistance < squaredMagnitudes * SQUARE_DISTANCE_CANCELLATION_GUARD) {
            return VectorUtil.squareDistance(query, values.vectorValue(node));
        }
        return squareDistance;
    }
}
