/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec.internal;

import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.util.VectorUtil;
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.apache.lucene.util.hnsw.UpdateableRandomVectorScorer;
import org.elasticsearch.lucene.store.IndexInputUtils;
import org.elasticsearch.lucene.store.SegmentBufferScratch;
import org.elasticsearch.simdvec.HasScaledInt8Factor;
import org.elasticsearch.simdvec.SimdVecLibrary;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * Scores pairs of scaled int8 vectors by ordinal, for graph construction and segment merging, reading the stored
 * bytes in place. A stored vector equals its factor times its bytes, so the dot product of two vectors is the int8
 * dot product of their bytes times both factors, and the cosine of two vectors is the cosine of their bytes. Those
 * two use the int8 kernels of the byte element type. The square distance is scored with the scaled int8 kernel
 * against the scoring vector decoded to floats once, which keeps the subtraction exact for near vectors.
 */
public abstract sealed class ScaledInt8VectorScorerSupplier implements RandomVectorScorerSupplier {

    private static final SimdVecLibrary DISTANCE_FUNCS = SimdVecLibrary.instance().orElseThrow(AssertionError::new);

    final int dims;
    final int vectorByteSize;
    final IndexInput input;
    final FloatVectorValues values;
    final HasScaledInt8Factor factors;
    final byte[] queryBytes;
    final FixedSizeSegmentScratch documentScratch;
    final AddressesScratch addrsScratch = new AddressesScratch();
    final OffsetsScratch offsetsScratch = new OffsetsScratch();
    final SegmentBufferScratch scoresScratch = new SegmentBufferScratch();

    protected ScaledInt8VectorScorerSupplier(IndexInput input, FloatVectorValues values) {
        this.input = input;
        this.values = values;
        this.factors = (HasScaledInt8Factor) values;
        this.dims = values.dimension();
        this.vectorByteSize = values.getVectorByteLength();
        this.queryBytes = new byte[vectorByteSize];
        this.documentScratch = new FixedSizeSegmentScratch(vectorByteSize);
    }

    protected final void checkOrdinal(int ord) {
        if (ord < 0 || ord >= values.size()) {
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

    final float readQueryFactor(int queryOrd) throws IOException {
        input.seek((long) queryOrd * vectorByteSize);
        input.readBytes(queryBytes, 0, vectorByteSize);
        return factors.factor(queryOrd);
    }

    /**
     * Called once per scoring ordinal, with the bytes of that vector in {@link #queryBytes} and its factor.
     */
    abstract void prepareQuery(float queryFactor);

    abstract float scoreOrd(int node) throws IOException;

    /**
     * Returns the largest score, or {@code NaN} when the addresses of the nodes could not be resolved.
     */
    abstract float bulkScoreOrds(int[] nodes, float[] scores, int numNodes) throws IOException;

    @Override
    public UpdateableRandomVectorScorer scorer() {
        return new UpdateableRandomVectorScorer.AbstractUpdateableRandomVectorScorer(values) {
            @Override
            public float score(int node) throws IOException {
                checkOrdinal(node);
                return scoreOrd(node);
            }

            @Override
            public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
                if (numNodes == 0) {
                    return Float.NEGATIVE_INFINITY;
                }
                float max = bulkScoreOrds(nodes, scores, numNodes);
                if (Float.isNaN(max) == false) {
                    return max;
                }
                max = Float.NEGATIVE_INFINITY;
                for (int i = 0; i < numNodes; i++) {
                    scores[i] = score(nodes[i]);
                    max = Math.max(max, scores[i]);
                }
                return max;
            }

            @Override
            public void setScoringOrdinal(int node) throws IOException {
                checkOrdinal(node);
                prepareQuery(readQueryFactor(node));
            }
        };
    }

    /**
     * Base for the similarities that run an int8 kernel over the bytes of both vectors.
     */
    abstract static sealed class Int8KernelSupplier extends ScaledInt8VectorScorerSupplier {
        private final FixedSizeSegmentScratch queryScratch;
        MemorySegment query;
        float queryFactor;

        Int8KernelSupplier(IndexInput input, FloatVectorValues values) {
            super(input, values);
            this.queryScratch = new FixedSizeSegmentScratch(vectorByteSize);
        }

        @Override
        void prepareQuery(float queryFactor) {
            query = queryScratch.apply(vectorByteSize);
            MemorySegment.copy(queryBytes, 0, query, ValueLayout.JAVA_BYTE, 0L, vectorByteSize);
            this.queryFactor = queryFactor;
        }

        abstract float kernel(MemorySegment document, MemorySegment query);

        abstract void bulkKernel(MemorySegment addresses, MemorySegment query, int numNodes, MemorySegment scores);

        abstract float toScore(float kernelResult, float documentFactor);

        @Override
        float scoreOrd(int node) throws IOException {
            float documentFactor = factors.factor(node);
            input.seek((long) node * vectorByteSize);
            float kernelResult = IndexInputUtils.withFloatSlice(
                input,
                vectorByteSize,
                documentScratch,
                document -> kernel(document, query)
            );
            return toScore(kernelResult, documentFactor);
        }

        @Override
        float bulkScoreOrds(int[] nodes, float[] scores, int numNodes) throws IOException {
            long[] offsets = vectorOffsets(nodes, numNodes);
            MemorySegment segment = scoresScratch.apply(numNodes * Float.BYTES);
            boolean resolved = IndexInputUtils.withSliceAddresses(
                input,
                offsets,
                vectorByteSize,
                numNodes,
                addrsScratch,
                addrs -> bulkKernel(addrs, query, numNodes, segment)
            );
            if (resolved == false) {
                return Float.NaN;
            }
            float max = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < numNodes; i++) {
                scores[i] = toScore(segment.getAtIndex(ValueLayout.JAVA_FLOAT, i), factors.factor(nodes[i]));
                max = Math.max(max, scores[i]);
            }
            return max;
        }
    }

    public static final class DotProductSupplier extends Int8KernelSupplier {
        private final boolean maximumInnerProduct;

        public DotProductSupplier(IndexInput input, FloatVectorValues values, boolean maximumInnerProduct) {
            super(input, values);
            this.maximumInnerProduct = maximumInnerProduct;
        }

        @Override
        float kernel(MemorySegment document, MemorySegment query) {
            return DISTANCE_FUNCS.dotProductI8(document, query, dims);
        }

        @Override
        void bulkKernel(MemorySegment addresses, MemorySegment query, int numNodes, MemorySegment scores) {
            DISTANCE_FUNCS.dotProductI8BulkSparse(addresses, query, dims, numNodes, scores);
        }

        @Override
        float toScore(float kernelResult, float documentFactor) {
            float dotProduct = queryFactor * documentFactor * kernelResult;
            return maximumInnerProduct ? VectorUtil.scaleMaxInnerProductScore(dotProduct) : VectorUtil.normalizeToUnitInterval(dotProduct);
        }

        @Override
        public DotProductSupplier copy() {
            return new DotProductSupplier(input.clone(), values, maximumInnerProduct);
        }
    }

    public static final class CosineSupplier extends Int8KernelSupplier {

        public CosineSupplier(IndexInput input, FloatVectorValues values) {
            super(input, values);
        }

        @Override
        float kernel(MemorySegment document, MemorySegment query) {
            return DISTANCE_FUNCS.cosineI8(document, query, dims);
        }

        @Override
        void bulkKernel(MemorySegment addresses, MemorySegment query, int numNodes, MemorySegment scores) {
            DISTANCE_FUNCS.cosineI8BulkSparse(addresses, query, dims, numNodes, scores);
        }

        @Override
        float toScore(float kernelResult, float documentFactor) {
            return (1 + kernelResult) / 2;
        }

        @Override
        public CosineSupplier copy() {
            return new CosineSupplier(input.clone(), values);
        }
    }

    /**
     * Square distance against the scoring vector decoded to floats, with the scaled int8 kernel applying each
     * document factor inside the subtraction.
     */
    public static final class EuclideanSupplier extends ScaledInt8VectorScorerSupplier {
        private final FixedSizeSegmentScratch queryScratch;
        private final SegmentBufferScratch factorsScratch = new SegmentBufferScratch();
        private MemorySegment query;

        public EuclideanSupplier(IndexInput input, FloatVectorValues values) {
            super(input, values);
            this.queryScratch = new FixedSizeSegmentScratch(dims * Float.BYTES);
        }

        @Override
        void prepareQuery(float queryFactor) {
            query = queryScratch.apply(dims * Float.BYTES);
            for (int i = 0; i < dims; i++) {
                query.setAtIndex(ValueLayout.JAVA_FLOAT, i, queryFactor * queryBytes[i]);
            }
        }

        @Override
        float scoreOrd(int node) throws IOException {
            float documentFactor = factors.factor(node);
            input.seek((long) node * vectorByteSize);
            float squareDistance = IndexInputUtils.withFloatSlice(
                input,
                vectorByteSize,
                documentScratch,
                document -> DISTANCE_FUNCS.squareDistanceDSI8QF32(document, query, documentFactor, dims)
            );
            return VectorUtil.normalizeDistanceToUnitInterval(squareDistance);
        }

        @Override
        float bulkScoreOrds(int[] nodes, float[] scores, int numNodes) throws IOException {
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
                addrs -> DISTANCE_FUNCS.squareDistanceDSI8QF32BulkSparse(addrs, query, factorsSegment, dims, numNodes, segment)
            );
            if (resolved == false) {
                return Float.NaN;
            }
            float max = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < numNodes; i++) {
                scores[i] = VectorUtil.normalizeDistanceToUnitInterval(segment.getAtIndex(ValueLayout.JAVA_FLOAT, i));
                max = Math.max(max, scores[i]);
            }
            return max;
        }

        @Override
        public EuclideanSupplier copy() {
            return new EuclideanSupplier(input.clone(), values);
        }
    }
}
