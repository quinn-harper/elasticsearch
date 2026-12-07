/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec.internal;

import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.FilterIndexInput;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.util.VectorUtil;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.elasticsearch.lucene.store.IndexInputUtils;
import org.elasticsearch.lucene.store.MemorySegmentAccessInputAccess;
import org.elasticsearch.lucene.store.SegmentBufferScratch;
import org.elasticsearch.simdvec.HasScaledInt8Factor;
import org.elasticsearch.simdvec.SimdVecLibrary;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;

/**
 * Scores a float query against scaled int8 vectors with the native kernels, reading the stored bytes in place.
 * Cosine is not handled here: it needs the magnitude of the stored bytes, which no kernel in this class computes.
 */
public abstract sealed class ScaledInt8VectorScorer extends RandomVectorScorer.AbstractRandomVectorScorer {

    private static final SimdVecLibrary DISTANCE_FUNCS = SimdVecLibrary.instance().orElseThrow(AssertionError::new);

    final int dimensions;
    final int vectorByteSize;
    final IndexInput input;
    final HasScaledInt8Factor factors;
    final MemorySegment query;
    final FixedSizeSegmentScratch scratch;
    final AddressesScratch addrsScratch = new AddressesScratch();
    final OffsetsScratch offsetsScratch = new OffsetsScratch();
    final SegmentBufferScratch scoresScratch = new SegmentBufferScratch();

    /**
     * Returns a scorer when the values expose their stored bytes and factors and the similarity is supported, or empty otherwise.
     */
    public static Optional<RandomVectorScorer> create(VectorSimilarityFunction sim, FloatVectorValues values, float[] queryVector) {
        if (queryVector.length != values.dimension()) {
            throw new IllegalArgumentException(
                "vector query dimension: " + queryVector.length + " differs from field dimension: " + values.dimension()
            );
        }
        if ((values instanceof HasScaledInt8Factor) == false) {
            return Optional.empty();
        }
        HasScaledInt8Factor factors = (HasScaledInt8Factor) values;
        IndexInput input = values instanceof HasIndexSlice slice ? slice.getSlice() : null;
        if (input == null) {
            return Optional.empty();
        }
        input = FilterIndexInput.unwrapOnlyTest(input);
        input = MemorySegmentAccessInputAccess.unwrap(input);
        if (input.length() < (long) values.getVectorByteLength() * values.size()) {
            throw new IllegalArgumentException("input length is less than expected vector data");
        }

        return switch (sim) {
            case DOT_PRODUCT -> Optional.of(new DotProductScorer(input, values, factors, queryVector, false));
            case MAXIMUM_INNER_PRODUCT -> Optional.of(new DotProductScorer(input, values, factors, queryVector, true));
            case EUCLIDEAN -> Optional.of(new EuclideanScorer(input, values, factors, queryVector));
            case COSINE -> Optional.empty();
        };
    }

    ScaledInt8VectorScorer(IndexInput input, FloatVectorValues values, HasScaledInt8Factor factors, float[] queryVector) {
        super(values);
        this.input = input;
        this.factors = factors;
        this.dimensions = values.dimension();
        this.vectorByteSize = values.getVectorByteLength();
        this.query = MemorySegmentUtils.nativeCopyOf(queryVector);
        this.scratch = new FixedSizeSegmentScratch(vectorByteSize);
    }

    final void checkOrdinal(int ord) {
        if (ord < 0 || ord >= maxOrd()) {
            throw new IllegalArgumentException("illegal ordinal: " + ord);
        }
    }

    final long[] vectorOffsets(int[] nodes, int numNodes) {
        long[] offsets = offsetsScratch.get(numNodes);
        for (int i = 0; i < numNodes; i++) {
            offsets[i] = (long) nodes[i] * vectorByteSize;
        }
        return offsets;
    }

    /**
     * Dot product and maximum inner product. The kernel sums over the stored bytes and the factor is applied to that sum.
     */
    public static final class DotProductScorer extends ScaledInt8VectorScorer {
        private final boolean maximumInnerProduct;

        DotProductScorer(
            IndexInput in,
            FloatVectorValues values,
            HasScaledInt8Factor factors,
            float[] query,
            boolean maximumInnerProduct
        ) {
            super(in, values, factors, query);
            this.maximumInnerProduct = maximumInnerProduct;
        }

        private float toScore(float dotProduct) {
            return maximumInnerProduct ? VectorUtil.scaleMaxInnerProductScore(dotProduct) : VectorUtil.normalizeToUnitInterval(dotProduct);
        }

        @Override
        public float score(int node) throws IOException {
            checkOrdinal(node);

            input.seek((long) node * vectorByteSize);
            float queryDotBytes = IndexInputUtils.withFloatSlice(
                input,
                vectorByteSize,
                scratch,
                memorySegment -> DISTANCE_FUNCS.dotProductDSI8QF32(memorySegment, query, dimensions)
            );
            return toScore(factors.factor(node) * queryDotBytes);
        }

        @Override
        public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
            if (numNodes == 0) {
                return Float.NEGATIVE_INFINITY;
            }

            long[] offsets = vectorOffsets(nodes, numNodes);
            MemorySegment segment = scoresScratch.apply(numNodes * Float.BYTES);
            boolean resolved = IndexInputUtils.withSliceAddresses(
                input,
                offsets,
                vectorByteSize,
                numNodes,
                addrsScratch,
                addrs -> DISTANCE_FUNCS.dotProductDSI8QF32BulkSparse(addrs, query, dimensions, numNodes, segment)
            );
            if (resolved) {
                float max = Float.NEGATIVE_INFINITY;
                for (int i = 0; i < numNodes; ++i) {
                    scores[i] = toScore(factors.factor(nodes[i]) * segment.getAtIndex(ValueLayout.JAVA_FLOAT, i));
                    max = Math.max(max, scores[i]);
                }
                return max;
            }
            return super.bulkScore(nodes, scores, numNodes);
        }
    }

    /**
     * Squared distance. The kernel takes the factor, so it works on the difference of each value.
     */
    public static final class EuclideanScorer extends ScaledInt8VectorScorer {
        private final SegmentBufferScratch factorsScratch = new SegmentBufferScratch();

        EuclideanScorer(IndexInput in, FloatVectorValues values, HasScaledInt8Factor factors, float[] query) {
            super(in, values, factors, query);
        }

        private static float toScore(float squareDistance) {
            return VectorUtil.normalizeDistanceToUnitInterval(squareDistance);
        }

        @Override
        public float score(int node) throws IOException {
            checkOrdinal(node);

            float factor = factors.factor(node);
            input.seek((long) node * vectorByteSize);
            float squareDistance = IndexInputUtils.withFloatSlice(
                input,
                vectorByteSize,
                scratch,
                memorySegment -> DISTANCE_FUNCS.squareDistanceDSI8QF32(memorySegment, query, factor, dimensions)
            );
            return toScore(squareDistance);
        }

        @Override
        public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
            if (numNodes == 0) {
                return Float.NEGATIVE_INFINITY;
            }

            long[] offsets = vectorOffsets(nodes, numNodes);
            MemorySegment factorsSegment = factorsScratch.apply(numNodes * Float.BYTES);
            for (int i = 0; i < numNodes; i++) {
                factorsSegment.setAtIndex(ValueLayout.JAVA_FLOAT, i, factors.factor(nodes[i]));
            }
            MemorySegment segment = scoresScratch.apply(numNodes * Float.BYTES);
            boolean resolved = IndexInputUtils.withSliceAddresses(
                input,
                offsets,
                vectorByteSize,
                numNodes,
                addrsScratch,
                addrs -> DISTANCE_FUNCS.squareDistanceDSI8QF32BulkSparse(addrs, query, factorsSegment, dimensions, numNodes, segment)
            );
            if (resolved) {
                float max = Float.NEGATIVE_INFINITY;
                for (int i = 0; i < numNodes; ++i) {
                    scores[i] = toScore(segment.getAtIndex(ValueLayout.JAVA_FLOAT, i));
                    max = Math.max(max, scores[i]);
                }
                return max;
            }
            return super.bulkScore(nodes, scores, numNodes);
        }
    }
}
