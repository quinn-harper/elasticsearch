/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

import org.apache.lucene.codecs.CodecUtil;
import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.store.NIOFSDirectory;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.apache.lucene.util.hnsw.UpdateableRandomVectorScorer;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.junit.BeforeClass;

import java.io.IOException;
import java.util.List;
import java.util.Optional;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.elasticsearch.index.codec.vectors.VectorTestUtils.randomFloatVector;
import static org.elasticsearch.simdvec.internal.vectorization.JdkFeatures.SUPPORTS_HEAP_SEGMENTS;
import static org.hamcrest.Matchers.closeTo;

/**
 * Checks the scaled int8 scorers that run the int8 kernels over the stored bytes of both vectors: the ordinal to
 * ordinal supplier used for graph building and merging, and the scorer for a query quantized the same way as the
 * stored vectors. Scores are compared with the Lucene similarity of the decoded float vectors.
 */
public class ScaledInt8VectorScorerFactoryTests extends AbstractVectorTestCase {

    private static final double RELATIVE_DELTA = 1e-5;
    private static final double ABSOLUTE_DELTA = 1e-6;
    private static final int TIMES = 50;

    @BeforeClass
    public static void requiresHeapSegments() {
        assumeTrue("scorer only supported on JDK 22+", SUPPORTS_HEAP_SEGMENTS);
    }

    public void testSupplierWithMMap() throws IOException {
        try (Directory dir = new MMapDirectory(createTempDir("testSupplierWithMMap"), MMapDirectory.DEFAULT_MAX_CHUNK_SIZE)) {
            testSupplierImpl(dir);
        }
    }

    public void testSupplierWithNIO() throws IOException {
        try (Directory dir = new NIOFSDirectory(createTempDir("testSupplierWithNIO"))) {
            testSupplierImpl(dir);
        }
    }

    public void testSupplierWithSmallChunks() throws IOException {
        long maxChunkSize = randomLongBetween(32, 128);
        try (Directory dir = new MMapDirectory(createTempDir("testSupplierWithSmallChunks"), maxChunkSize)) {
            testSupplierImpl(dir);
        }
    }

    private void testSupplierImpl(Directory dir) throws IOException {
        Dataset dataset = Dataset.random(randomIntBetween(1, 2048), randomIntBetween(2, 100));
        String fileName = "testSupplier-" + dir.getClass().getSimpleName() + "-" + dataset.dims;
        dataset.write(dir, fileName);
        List<Integer> ids = IntStream.range(0, dataset.size).boxed().collect(Collectors.toList());
        try (IndexInput in = dir.openInput(fileName, IOContext.DEFAULT)) {
            for (int times = 0; times < TIMES; times++) {
                int queryOrd = randomIntBetween(0, dataset.size - 1);
                int[] nodes = shuffledList(ids).stream().mapToInt(i -> i).toArray();
                for (VectorSimilarityType sim : VectorSimilarityType.values()) {
                    TestValues values = dataset.values(in);
                    Optional<RandomVectorScorerSupplier> supplier = factory.getScaledInt8VectorScorerSupplier(sim, in, values);
                    assertTrue(sim.toString(), supplier.isPresent());
                    UpdateableRandomVectorScorer scorer = supplier.get().scorer();
                    scorer.setScoringOrdinal(queryOrd);

                    float[] scores = new float[dataset.size];
                    scorer.bulkScore(nodes, scores, nodes.length);
                    for (int i = 0; i < dataset.size; i++) {
                        float expected = sim.function().compare(dataset.decoded[queryOrd], dataset.decoded[nodes[i]]);
                        assertThat(sim + " bulk ord " + nodes[i], (double) scores[i], closeTo(expected, delta(expected)));
                        assertThat(sim + " ord " + nodes[i], (double) scorer.score(nodes[i]), closeTo(expected, delta(expected)));
                    }
                    assertEquals(Float.NEGATIVE_INFINITY, scorer.bulkScore(new int[0], new float[0], 0), 0f);
                }
            }
        }
    }

    public void testSupplierCopyScoresTheSame() throws IOException {
        Dataset dataset = Dataset.random(randomIntBetween(1, 512), randomIntBetween(2, 50));
        try (Directory dir = new MMapDirectory(createTempDir("testSupplierCopy"))) {
            String fileName = "testSupplierCopy-" + dataset.dims;
            dataset.write(dir, fileName);
            try (IndexInput in = dir.openInput(fileName, IOContext.DEFAULT)) {
                VectorSimilarityType sim = randomFrom(VectorSimilarityType.values());
                RandomVectorScorerSupplier supplier = factory.getScaledInt8VectorScorerSupplier(sim, in, dataset.values(in)).get();
                RandomVectorScorerSupplier copy = supplier.copy();
                int queryOrd = randomIntBetween(0, dataset.size - 1);
                int node = randomIntBetween(0, dataset.size - 1);
                UpdateableRandomVectorScorer scorer = supplier.scorer();
                UpdateableRandomVectorScorer copiedScorer = copy.scorer();
                scorer.setScoringOrdinal(queryOrd);
                copiedScorer.setScoringOrdinal(queryOrd);
                assertEquals(scorer.score(node), copiedScorer.score(node), 0f);
            }
        }
    }

    public void testSupplierNeedsFactors() throws IOException {
        Dataset dataset = Dataset.random(randomIntBetween(1, 64), randomIntBetween(2, 10));
        try (Directory dir = new MMapDirectory(createTempDir("testSupplierNeedsFactors"))) {
            String fileName = "testSupplierNeedsFactors-" + dataset.dims;
            dataset.write(dir, fileName);
            try (IndexInput in = dir.openInput(fileName, IOContext.DEFAULT)) {
                FloatVectorValues plainValues = new PlainValues(dataset.values(in));
                for (VectorSimilarityType sim : VectorSimilarityType.values()) {
                    assertTrue(factory.getScaledInt8VectorScorerSupplier(sim, in, plainValues).isEmpty());
                }
            }
        }
    }

    public void testQuantizedQueryScorerWithMMap() throws IOException {
        try (Directory dir = new MMapDirectory(createTempDir("testQuantizedQueryScorerWithMMap"))) {
            testQuantizedQueryScorerImpl(dir);
        }
    }

    public void testQuantizedQueryScorerWithNIO() throws IOException {
        try (Directory dir = new NIOFSDirectory(createTempDir("testQuantizedQueryScorerWithNIO"))) {
            testQuantizedQueryScorerImpl(dir);
        }
    }

    public void testQuantizedQueryScorerBulkFallback() throws IOException {
        try (Directory dir = new MMapDirectory(createTempDir("testQuantizedQueryScorerBulkFallback"), 32)) {
            testQuantizedQueryScorerImpl(dir);
        }
    }

    private void testQuantizedQueryScorerImpl(Directory dir) throws IOException {
        Dataset dataset = Dataset.random(randomIntBetween(1, 2048), randomIntBetween(2, 100));
        String fileName = "testQuantizedQueryScorer-" + dir.getClass().getSimpleName() + "-" + dataset.dims;
        dataset.write(dir, fileName);
        List<Integer> ids = IntStream.range(0, dataset.size).boxed().collect(Collectors.toList());
        try (IndexInput in = dir.openInput(fileName, IOContext.DEFAULT)) {
            for (int times = 0; times < TIMES; times++) {
                float[] query = randomFloatVector(dataset.dims);
                byte[] quantizedQuery = new byte[dataset.dims];
                float queryScale = ScaledInt8.encode(query, quantizedQuery);
                float[] decodedQuery = new float[dataset.dims];
                ScaledInt8.decode(quantizedQuery, queryScale, decodedQuery);
                float queryFactor = queryScale / ScaledInt8.MAX_QUANTIZED_VALUE;
                int[] nodes = shuffledList(ids).stream().mapToInt(i -> i).toArray();

                for (VectorSimilarityFunction sim : VectorSimilarityFunction.values()) {
                    TestValues values = dataset.values(in);
                    Optional<RandomVectorScorer> scorer = factory.getScaledInt8VectorScorer(sim, values, quantizedQuery, queryFactor);
                    if (sim == VectorSimilarityFunction.EUCLIDEAN) {
                        assertTrue(scorer.isEmpty());
                        continue;
                    }
                    assertTrue(sim.toString(), scorer.isPresent());
                    float[] scores = new float[dataset.size];
                    scorer.get().bulkScore(nodes, scores, nodes.length);
                    for (int i = 0; i < dataset.size; i++) {
                        float expected = sim.compare(decodedQuery, dataset.decoded[nodes[i]]);
                        assertThat(sim + " bulk ord " + nodes[i], (double) scores[i], closeTo(expected, delta(expected)));
                        assertThat(sim + " ord " + nodes[i], (double) scorer.get().score(nodes[i]), closeTo(expected, delta(expected)));
                    }
                    assertEquals(Float.NEGATIVE_INFINITY, scorer.get().bulkScore(new int[0], new float[0], 0), 0f);
                }
            }
        }
    }

    public void testQuantizedQueryScorerRejectsWrongDimension() throws IOException {
        Dataset dataset = Dataset.random(randomIntBetween(2, 64), randomIntBetween(2, 10));
        try (Directory dir = new MMapDirectory(createTempDir("testQuantizedQueryScorerRejectsWrongDimension"))) {
            String fileName = "testQuantizedQueryScorerRejectsWrongDimension-" + dataset.dims;
            dataset.write(dir, fileName);
            try (IndexInput in = dir.openInput(fileName, IOContext.DEFAULT)) {
                TestValues values = dataset.values(in);
                expectThrows(
                    IllegalArgumentException.class,
                    () -> factory.getScaledInt8VectorScorer(VectorSimilarityFunction.DOT_PRODUCT, values, new byte[dataset.dims - 1], 1f)
                );
            }
        }
    }

    private static double delta(float expected) {
        return Math.max(Math.abs(expected) * RELATIVE_DELTA, ABSOLUTE_DELTA);
    }

    /**
     * Random float vectors with their scaled int8 encoding: the bytes written to the index input, the factor of each
     * vector, and the vector as it decodes, which is what the scores are compared against.
     */
    private static final class Dataset {
        final int dims;
        final int size;
        final byte[][] quantized;
        final float[] factors;
        final float[][] decoded;

        private Dataset(int dims, int size, byte[][] quantized, float[] factors, float[][] decoded) {
            this.dims = dims;
            this.size = size;
            this.quantized = quantized;
            this.factors = factors;
            this.decoded = decoded;
        }

        static Dataset random(int dims, int size) {
            byte[][] quantized = new byte[size][dims];
            float[] factors = new float[size];
            float[][] decoded = new float[size][dims];
            for (int ord = 0; ord < size; ord++) {
                float[] vector = randomFloatVector(dims);
                float scale = ScaledInt8.encode(vector, quantized[ord]);
                factors[ord] = scale / ScaledInt8.MAX_QUANTIZED_VALUE;
                ScaledInt8.decode(quantized[ord], scale, decoded[ord]);
            }
            return new Dataset(dims, size, quantized, factors, decoded);
        }

        void write(Directory dir, String fileName) throws IOException {
            try (IndexOutput out = dir.createOutput(fileName, IOContext.DEFAULT)) {
                for (byte[] vector : quantized) {
                    out.writeBytes(vector, vector.length);
                }
                CodecUtil.writeFooter(out);
            }
        }

        TestValues values(IndexInput in) {
            return new TestValues(dims, size, in, factors);
        }
    }

    /**
     * Float vector values over the bytes in an index input, with the factors held on heap, as the scorers see them.
     */
    private static class TestValues extends FloatVectorValues implements HasIndexSlice, HasScaledInt8Factor {
        private final int dims;
        private final int size;
        private final IndexInput input;
        private final float[] factors;
        private final byte[] bytes;
        private final float[] value;

        TestValues(int dims, int size, IndexInput input, float[] factors) {
            this.dims = dims;
            this.size = size;
            this.input = input;
            this.factors = factors;
            this.bytes = new byte[dims];
            this.value = new float[dims];
        }

        @Override
        public float[] vectorValue(int ord) throws IOException {
            input.seek((long) ord * dims);
            input.readBytes(bytes, 0, dims);
            for (int i = 0; i < dims; i++) {
                value[i] = factors[ord] * bytes[i];
            }
            return value;
        }

        @Override
        public float factor(int ord) {
            return factors[ord];
        }

        @Override
        public IndexInput getSlice() {
            return input;
        }

        @Override
        public int getVectorByteLength() {
            return dims;
        }

        @Override
        public int dimension() {
            return dims;
        }

        @Override
        public int size() {
            return size;
        }

        @Override
        public DocIndexIterator iterator() {
            return createDenseIterator();
        }

        @Override
        public TestValues copy() {
            return new TestValues(dims, size, input.clone(), factors);
        }
    }

    /**
     * The same vectors without the factors, which the supplier must refuse.
     */
    private static final class PlainValues extends FloatVectorValues implements HasIndexSlice {
        private final TestValues delegate;

        PlainValues(TestValues delegate) {
            this.delegate = delegate;
        }

        @Override
        public float[] vectorValue(int ord) throws IOException {
            return delegate.vectorValue(ord);
        }

        @Override
        public IndexInput getSlice() {
            return delegate.getSlice();
        }

        @Override
        public int getVectorByteLength() {
            return delegate.getVectorByteLength();
        }

        @Override
        public int dimension() {
            return delegate.dimension();
        }

        @Override
        public int size() {
            return delegate.size();
        }

        @Override
        public DocIndexIterator iterator() {
            return createDenseIterator();
        }

        @Override
        public PlainValues copy() {
            return new PlainValues(delegate.copy());
        }
    }
}
