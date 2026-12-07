/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.es93;

import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.index.codec.vectors.es97.ScaledInt8VectorScorer;
import org.elasticsearch.index.codec.vectors.es97.ScaledInt8VectorValues;
import org.elasticsearch.simdvec.ESVectorizationProvider;
import org.elasticsearch.simdvec.VectorScorerFactory;
import org.elasticsearch.simdvec.VectorSimilarityType;

import java.io.IOException;
import java.util.Optional;

public class ES93GenericFlatVectorScorer implements FlatVectorsScorer {

    private static final VectorScorerFactory FACTORY = ESVectorizationProvider.getInstance().getVectorScorerFactory();
    private static final FlatVectorsScorer FALLBACK = FACTORY.newFlatVectorsScorer();

    /**
     * When set, a float query against scaled int8 vectors is quantized to scaled int8 as well and scored over the
     * bytes of both with the int8 kernels. This trades a small rounding error on the query for integer arithmetic.
     * Off by default until the trade-off is measured; the float query path is used otherwise.
     */
    private static final boolean SCALED_INT8_QUANTIZE_QUERY = Boolean.parseBoolean(
        System.getProperty("es.vector.scaled_int8.quantize_query", "false")
    );

    public static final ES93GenericFlatVectorScorer INSTANCE = new ES93GenericFlatVectorScorer();

    private static boolean isBFloat16(KnnVectorValues values) {
        return values.getEncoding() == VectorEncoding.FLOAT32 && values.getVectorByteLength() == values.dimension() * 2;
    }

    private static boolean isScaledInt8(KnnVectorValues values) {
        return values.getEncoding() == VectorEncoding.FLOAT32 && values.getVectorByteLength() == values.dimension();
    }

    @Override
    public RandomVectorScorerSupplier getRandomVectorScorerSupplier(
        VectorSimilarityFunction similarityFunction,
        KnnVectorValues vectorValues
    ) throws IOException {
        if (isScaledInt8(vectorValues)) {
            if (vectorValues instanceof HasIndexSlice sl) {
                Optional<RandomVectorScorerSupplier> scorer = FACTORY.getScaledInt8VectorScorerSupplier(
                    VectorSimilarityType.of(similarityFunction),
                    sl.getSlice(),
                    (FloatVectorValues) vectorValues
                );
                if (scorer.isPresent()) {
                    return scorer.get();
                }
            }
            return FALLBACK.getRandomVectorScorerSupplier(similarityFunction, vectorValues);
        }
        if (vectorValues instanceof HasIndexSlice sl) {
            Optional<RandomVectorScorerSupplier> scorer;
            if (isBFloat16(vectorValues)) {
                scorer = FACTORY.getBFloat16VectorScorerSupplier(
                    VectorSimilarityType.of(similarityFunction),
                    sl.getSlice(),
                    (FloatVectorValues) vectorValues
                );
            } else {
                scorer = switch (vectorValues.getEncoding()) {
                    case BYTE -> FACTORY.getInt8VectorScorerSupplier(
                        VectorSimilarityType.of(similarityFunction),
                        sl.getSlice(),
                        (ByteVectorValues) vectorValues
                    );
                    case FLOAT32 -> FACTORY.getFloat32VectorScorerSupplier(
                        VectorSimilarityType.of(similarityFunction),
                        sl.getSlice(),
                        (FloatVectorValues) vectorValues
                    );
                };
            }
            if (scorer.isPresent()) {
                return scorer.get();
            }
        }
        return FALLBACK.getRandomVectorScorerSupplier(similarityFunction, vectorValues);
    }

    @Override
    public RandomVectorScorer getRandomVectorScorer(
        VectorSimilarityFunction similarityFunction,
        KnnVectorValues vectorValues,
        float[] target
    ) throws IOException {
        if (isScaledInt8(vectorValues)) {
            if (SCALED_INT8_QUANTIZE_QUERY) {
                byte[] quantizedQuery = new byte[target.length];
                float queryFactor = ScaledInt8.encode(target, quantizedQuery) / ScaledInt8.MAX_QUANTIZED_VALUE;
                Optional<RandomVectorScorer> symmetricScorer = FACTORY.getScaledInt8VectorScorer(
                    similarityFunction,
                    (FloatVectorValues) vectorValues,
                    quantizedQuery,
                    queryFactor
                );
                if (symmetricScorer.isPresent()) {
                    return symmetricScorer.get();
                }
            }
            Optional<RandomVectorScorer> nativeScorer = FACTORY.getScaledInt8VectorScorer(
                similarityFunction,
                (FloatVectorValues) vectorValues,
                target
            );
            if (nativeScorer.isPresent()) {
                return nativeScorer.get();
            }
            if (vectorValues instanceof ScaledInt8VectorValues scaledInt8VectorValues) {
                return new ScaledInt8VectorScorer(similarityFunction, scaledInt8VectorValues, target);
            }
            return FALLBACK.getRandomVectorScorer(similarityFunction, vectorValues, target);
        }
        Optional<RandomVectorScorer> scorer;
        if (isBFloat16(vectorValues)) {
            scorer = FACTORY.getBFloat16VectorScorer(similarityFunction, (FloatVectorValues) vectorValues, target);
        } else {
            scorer = FACTORY.getFloat32VectorScorer(similarityFunction, (FloatVectorValues) vectorValues, target);
        }
        if (scorer.isPresent()) {
            return scorer.get();
        }
        return FALLBACK.getRandomVectorScorer(similarityFunction, vectorValues, target);
    }

    @Override
    public RandomVectorScorer getRandomVectorScorer(
        VectorSimilarityFunction similarityFunction,
        KnnVectorValues vectorValues,
        byte[] target
    ) throws IOException {
        var scorer = FACTORY.getInt8VectorScorer(similarityFunction, (ByteVectorValues) vectorValues, target);
        if (scorer.isPresent()) {
            return scorer.get();
        }
        return FALLBACK.getRandomVectorScorer(similarityFunction, vectorValues, target);
    }

    @Override
    public String toString() {
        return "ES93GenericFlatVectorScorer(delegate=" + FALLBACK + ")";
    }
}
