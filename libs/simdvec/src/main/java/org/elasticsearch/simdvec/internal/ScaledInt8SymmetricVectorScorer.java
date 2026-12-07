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
 * Scores a query that was itself quantized to scaled int8 against scaled int8 vectors with the int8 kernels of the
 * byte element type. The dot product of the query with a stored vector is the int8 dot product of their bytes
 * times both factors, and their cosine is the cosine of their bytes. Quantizing the query adds its own rounding
 * error on top of the stored one, which {@link ScaledInt8VectorScorer} does not have, in exchange for integer
 * arithmetic over the bytes. Square distance is not handled here, since it needs the magnitude of every stored
 * vector, which no int8 kernel returns alongside the dot product.
 */
public abstract sealed class ScaledInt8SymmetricVectorScorer extends RandomVectorScorer.AbstractRandomVectorScorer {

    private static final SimdVecLibrary DISTANCE_FUNCS = SimdVecLibrary.instance().orElseThrow(AssertionError::new);

    final int dimensions;
    final int vectorByteSize;
    final IndexInput input;
    final HasScaledInt8Factor factors;
    final MemorySegment query;
    final float queryFactor;
    final FixedSizeSegmentScratch scratch;
    final AddressesScratch addrsScratch = new AddressesScratch();
    final OffsetsScratch offsetsScratch = new OffsetsScratch();
    final SegmentBufferScratch scoresScratch = new SegmentBufferScratch();

    /**
     * Returns a scorer when the values expose their stored bytes and factors and the similarity is supported, or empty otherwise.
     *
     * @param quantizedQuery the query encoded the same way as the stored vectors
     * @param queryFactor the factor each byte of the quantized query is multiplied by to give its float value
     */
    public static Optional<RandomVectorScorer> create(
        VectorSimilarityFunction sim,
        FloatVectorValues values,
        byte[] quantizedQuery,
        float queryFactor
    ) {
        if (quantizedQuery.length != values.dimension()) {
            throw new IllegalArgumentException(
                "vector query dimension: " + quantizedQuery.length + " differs from field dimension: " + values.dimension()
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
            case DOT_PRODUCT -> Optional.of(new DotProductScorer(input, values, factors, quantizedQuery, queryFactor, false));
            case MAXIMUM_INNER_PRODUCT -> Optional.of(new DotProductScorer(input, values, factors, quantizedQuery, queryFactor, true));
            case COSINE -> Optional.of(new CosineScorer(input, values, factors, quantizedQuery, queryFactor));
            case EUCLIDEAN -> Optional.empty();
        };
    }

    ScaledInt8SymmetricVectorScorer(
        IndexInput input,
        FloatVectorValues values,
        HasScaledInt8Factor factors,
        byte[] quantizedQuery,
        float queryFactor
    ) {
        super(values);
        this.input = input;
        this.factors = factors;
        this.dimensions = values.dimension();
        this.vectorByteSize = values.getVectorByteLength();
        this.query = MemorySegmentUtils.nativeCopyOf(quantizedQuery);
        this.queryFactor = queryFactor;
        this.scratch = new FixedSizeSegmentScratch(vectorByteSize);
    }

    final void checkOrdinal(int ord) {
        if (ord < 0 || ord >= maxOrd()) {
            throw new IllegalArgumentException("illegal ordinal: " + ord);
        }
    }

    abstract float kernel(MemorySegment document);

    abstract void bulkKernel(MemorySegment addresses, int numNodes, MemorySegment scores);

    abstract float toScore(float kernelResult, float documentFactor);

    @Override
    public float score(int node) throws IOException {
        checkOrdinal(node);
        float documentFactor = factors.factor(node);
        input.seek((long) node * vectorByteSize);
        float kernelResult = IndexInputUtils.withFloatSlice(input, vectorByteSize, scratch, this::kernel);
        return toScore(kernelResult, documentFactor);
    }

    @Override
    public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
        if (numNodes == 0) {
            return Float.NEGATIVE_INFINITY;
        }
        long[] offsets = offsetsScratch.get(numNodes);
        for (int i = 0; i < numNodes; i++) {
            offsets[i] = (long) nodes[i] * vectorByteSize;
        }
        MemorySegment segment = scoresScratch.apply(numNodes * Float.BYTES);
        boolean resolved = IndexInputUtils.withSliceAddresses(
            input,
            offsets,
            vectorByteSize,
            numNodes,
            addrsScratch,
            addrs -> bulkKernel(addrs, numNodes, segment)
        );
        if (resolved == false) {
            return super.bulkScore(nodes, scores, numNodes);
        }
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < numNodes; i++) {
            scores[i] = toScore(segment.getAtIndex(ValueLayout.JAVA_FLOAT, i), factors.factor(nodes[i]));
            max = Math.max(max, scores[i]);
        }
        return max;
    }

    public static final class DotProductScorer extends ScaledInt8SymmetricVectorScorer {
        private final boolean maximumInnerProduct;

        DotProductScorer(
            IndexInput input,
            FloatVectorValues values,
            HasScaledInt8Factor factors,
            byte[] quantizedQuery,
            float queryFactor,
            boolean maximumInnerProduct
        ) {
            super(input, values, factors, quantizedQuery, queryFactor);
            this.maximumInnerProduct = maximumInnerProduct;
        }

        @Override
        float kernel(MemorySegment document) {
            return DISTANCE_FUNCS.dotProductI8(document, query, dimensions);
        }

        @Override
        void bulkKernel(MemorySegment addresses, int numNodes, MemorySegment scores) {
            DISTANCE_FUNCS.dotProductI8BulkSparse(addresses, query, dimensions, numNodes, scores);
        }

        @Override
        float toScore(float kernelResult, float documentFactor) {
            float dotProduct = queryFactor * documentFactor * kernelResult;
            return maximumInnerProduct ? VectorUtil.scaleMaxInnerProductScore(dotProduct) : VectorUtil.normalizeToUnitInterval(dotProduct);
        }
    }

    public static final class CosineScorer extends ScaledInt8SymmetricVectorScorer {

        CosineScorer(IndexInput input, FloatVectorValues values, HasScaledInt8Factor factors, byte[] quantizedQuery, float queryFactor) {
            super(input, values, factors, quantizedQuery, queryFactor);
        }

        @Override
        float kernel(MemorySegment document) {
            return DISTANCE_FUNCS.cosineI8(document, query, dimensions);
        }

        @Override
        void bulkKernel(MemorySegment addresses, int numNodes, MemorySegment scores) {
            DISTANCE_FUNCS.cosineI8BulkSparse(addresses, query, dimensions, numNodes, scores);
        }

        @Override
        float toScore(float kernelResult, float documentFactor) {
            return (1 + kernelResult) / 2;
        }
    }
}
