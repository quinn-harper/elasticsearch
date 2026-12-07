/*
 * @notice
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Modifications copyright (C) 2026 Elasticsearch B.V.
 */
package org.elasticsearch.index.codec.vectors.es97;

import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene90.IndexedDISI;
import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.codecs.lucene95.OrdToDocDISIReaderConfiguration;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.VectorScorer;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.util.Bits;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.apache.lucene.util.packed.DirectMonotonicReader;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.index.codec.vectors.VectorScoringUtils;

import java.io.IOException;

/**
 * Reads scaled int8 vectors and their trailers, the scale of each vector, from an index input and decodes the
 * vectors to floats on access.
 */
public abstract class OffHeapScaledInt8VectorValues extends ScaledInt8VectorValues implements HasIndexSlice {

    protected final int dimension;
    protected final int size;
    protected final IndexInput slice;
    protected final IndexInput trailersSlice;
    protected final int byteSize;
    protected int lastQuantizedOrd = -1;
    protected final byte[] quantizedBytes;
    protected int lastTrailerOrd = -1;
    protected float lastScale;
    protected int lastFloatOrd = -1;
    protected final float[] value;
    protected final VectorSimilarityFunction similarityFunction;
    protected final FlatVectorsScorer flatVectorsScorer;

    OffHeapScaledInt8VectorValues(
        int dimension,
        int size,
        IndexInput slice,
        IndexInput trailersSlice,
        int byteSize,
        FlatVectorsScorer flatVectorsScorer,
        VectorSimilarityFunction similarityFunction
    ) {
        this.dimension = dimension;
        this.size = size;
        this.slice = slice;
        this.trailersSlice = trailersSlice;
        this.byteSize = byteSize;
        this.similarityFunction = similarityFunction;
        this.flatVectorsScorer = flatVectorsScorer;
        quantizedBytes = new byte[dimension * ScaledInt8.BYTES_PER_DIMENSION];
        value = new float[dimension];
    }

    @Override
    public int dimension() {
        return dimension;
    }

    @Override
    public int size() {
        return size;
    }

    @Override
    public IndexInput getSlice() {
        return slice;
    }

    @Override
    public int getVectorByteLength() {
        return dimension * ScaledInt8.BYTES_PER_DIMENSION;
    }

    @Override
    public float[] vectorValue(int targetOrd) throws IOException {
        if (lastFloatOrd == targetOrd) {
            return value;
        }
        byte[] bytes = quantizedVectorBytes(targetOrd);
        ScaledInt8.decode(bytes, scale(targetOrd), value);
        lastFloatOrd = targetOrd;
        return value;
    }

    @Override
    public byte[] quantizedVectorBytes(int targetOrd) throws IOException {
        if (lastQuantizedOrd == targetOrd) {
            return quantizedBytes;
        }
        slice.seek((long) targetOrd * byteSize);
        slice.readBytes(quantizedBytes, 0, quantizedBytes.length);
        lastQuantizedOrd = targetOrd;
        return quantizedBytes;
    }

    @Override
    public float scale(int targetOrd) throws IOException {
        if (lastTrailerOrd == targetOrd) {
            return lastScale;
        }
        trailersSlice.seek((long) targetOrd * ScaledInt8.SCALE_BYTES);
        lastScale = Float.intBitsToFloat(trailersSlice.readInt());
        lastTrailerOrd = targetOrd;
        return lastScale;
    }

    static OffHeapScaledInt8VectorValues load(
        VectorSimilarityFunction vectorSimilarityFunction,
        FlatVectorsScorer flatVectorsScorer,
        OrdToDocDISIReaderConfiguration configuration,
        VectorEncoding vectorEncoding,
        int dimension,
        int size,
        long vectorDataOffset,
        long vectorDataLength,
        long trailersOffset,
        IndexInput vectorData
    ) throws IOException {
        if (configuration.isEmpty() || vectorEncoding != VectorEncoding.FLOAT32) {
            return new EmptyOffHeapVectorValues(dimension, flatVectorsScorer, vectorSimilarityFunction);
        }
        IndexInput bytesSlice = vectorData.slice("vector-data", vectorDataOffset, vectorDataLength);
        IndexInput trailersSlice = vectorData.slice("vector-trailers", trailersOffset, (long) size * ScaledInt8.SCALE_BYTES);
        int byteSize = dimension * ScaledInt8.BYTES_PER_DIMENSION;
        if (configuration.isDense()) {
            return new DenseOffHeapVectorValues(
                dimension,
                size,
                bytesSlice,
                trailersSlice,
                byteSize,
                flatVectorsScorer,
                vectorSimilarityFunction
            );
        } else {
            return new SparseOffHeapVectorValues(
                configuration,
                vectorData,
                bytesSlice,
                trailersSlice,
                dimension,
                size,
                byteSize,
                flatVectorsScorer,
                vectorSimilarityFunction
            );
        }
    }

    /**
     * Dense vector values that are stored off-heap. This is the most common case when every doc has a
     * vector.
     */
    public static class DenseOffHeapVectorValues extends OffHeapScaledInt8VectorValues {

        public DenseOffHeapVectorValues(
            int dimension,
            int size,
            IndexInput slice,
            IndexInput trailersSlice,
            int byteSize,
            FlatVectorsScorer flatVectorsScorer,
            VectorSimilarityFunction similarityFunction
        ) {
            super(dimension, size, slice, trailersSlice, byteSize, flatVectorsScorer, similarityFunction);
        }

        @Override
        public DenseOffHeapVectorValues copy() throws IOException {
            return new DenseOffHeapVectorValues(
                dimension,
                size,
                slice.clone(),
                trailersSlice.clone(),
                byteSize,
                flatVectorsScorer,
                similarityFunction
            );
        }

        @Override
        public int ordToDoc(int ord) {
            return ord;
        }

        @Override
        public Bits getAcceptOrds(Bits acceptDocs) {
            return acceptDocs;
        }

        @Override
        public DocIndexIterator iterator() {
            return createDenseIterator();
        }

        @Override
        public VectorScorer scorer(float[] query) throws IOException {
            DenseOffHeapVectorValues copy = copy();
            DocIndexIterator iterator = copy.iterator();
            RandomVectorScorer randomVectorScorer = flatVectorsScorer.getRandomVectorScorer(similarityFunction, copy, query);
            return VectorScoringUtils.denseVectorScorer(randomVectorScorer, iterator);
        }
    }

    private static class SparseOffHeapVectorValues extends OffHeapScaledInt8VectorValues {
        private final DirectMonotonicReader ordToDoc;
        private final IndexedDISI disi;
        private final IndexInput dataIn;
        private final OrdToDocDISIReaderConfiguration configuration;

        SparseOffHeapVectorValues(
            OrdToDocDISIReaderConfiguration configuration,
            IndexInput dataIn,
            IndexInput slice,
            IndexInput trailersSlice,
            int dimension,
            int size,
            int byteSize,
            FlatVectorsScorer flatVectorsScorer,
            VectorSimilarityFunction similarityFunction
        ) throws IOException {

            super(dimension, size, slice, trailersSlice, byteSize, flatVectorsScorer, similarityFunction);
            this.configuration = configuration;
            this.dataIn = dataIn;
            this.ordToDoc = configuration.getDirectMonotonicReader(dataIn);
            this.disi = configuration.getIndexedDISI(dataIn);
        }

        @Override
        public SparseOffHeapVectorValues copy() throws IOException {
            return new SparseOffHeapVectorValues(
                configuration,
                dataIn,
                slice.clone(),
                trailersSlice.clone(),
                dimension,
                size,
                byteSize,
                flatVectorsScorer,
                similarityFunction
            );
        }

        @Override
        public int ordToDoc(int ord) {
            return (int) ordToDoc.get(ord);
        }

        @Override
        public Bits getAcceptOrds(Bits acceptDocs) {
            if (acceptDocs == null) {
                return null;
            }
            return new Bits() {
                @Override
                public boolean get(int index) {
                    return acceptDocs.get(ordToDoc(index));
                }

                @Override
                public int length() {
                    return size;
                }
            };
        }

        @Override
        public DocIndexIterator iterator() {
            return IndexedDISI.asDocIndexIterator(disi);
        }

        @Override
        public VectorScorer scorer(float[] query) throws IOException {
            SparseOffHeapVectorValues copy = copy();
            DocIndexIterator iterator = copy.iterator();
            RandomVectorScorer randomVectorScorer = flatVectorsScorer.getRandomVectorScorer(similarityFunction, copy, query);
            return VectorScoringUtils.sparseVectorScorer(randomVectorScorer, iterator);
        }
    }

    private static class EmptyOffHeapVectorValues extends OffHeapScaledInt8VectorValues {

        EmptyOffHeapVectorValues(int dimension, FlatVectorsScorer flatVectorsScorer, VectorSimilarityFunction similarityFunction) {
            super(dimension, 0, null, null, 0, flatVectorsScorer, similarityFunction);
        }

        @Override
        public int dimension() {
            return super.dimension();
        }

        @Override
        public int size() {
            return 0;
        }

        @Override
        public EmptyOffHeapVectorValues copy() {
            throw new UnsupportedOperationException();
        }

        @Override
        public float[] vectorValue(int targetOrd) {
            throw new UnsupportedOperationException();
        }

        @Override
        public byte[] quantizedVectorBytes(int targetOrd) {
            throw new UnsupportedOperationException();
        }

        @Override
        public float scale(int targetOrd) {
            throw new UnsupportedOperationException();
        }

        @Override
        public DocIndexIterator iterator() {
            return createDenseIterator();
        }

        @Override
        public Bits getAcceptOrds(Bits acceptDocs) {
            return null;
        }

        @Override
        public VectorScorer scorer(float[] query) {
            return null;
        }
    }
}
