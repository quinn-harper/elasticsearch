/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.es97;

import org.apache.lucene.codecs.Codec;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.perfield.PerFieldKnnVectorsFormat;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.document.StringField;
import org.apache.lucene.index.CodecReader;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.Directory;
import org.apache.lucene.tests.util.TestUtil;
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.apache.lucene.util.hnsw.UpdateableRandomVectorScorer;
import org.elasticsearch.index.codec.vectors.BaseBFloat16KnnVectorsFormatTestCase;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.index.codec.vectors.es93.ES93FlatVectorFormat;
import org.elasticsearch.index.codec.vectors.es93.ES93GenericFlatVectorScorer;
import org.elasticsearch.index.mapper.vectors.DenseVectorFieldMapper;
import org.junit.AssumptionViolatedException;

import java.io.IOException;
import java.util.stream.IntStream;

import static org.apache.lucene.index.VectorSimilarityFunction.DOT_PRODUCT;
import static org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
import static org.hamcrest.Matchers.aMapWithSize;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.hasEntry;

/**
 * Tests the flat format with {@code scaled_int8} raw vectors. The lossy-storage versions of the Lucene tests are
 * taken from the bfloat16 base class: it accepts values within 1% of the largest value of a vector, and a scaled
 * int8 value is at most half a step, 1/254 of the largest magnitude, away from its input.
 */
public class ES97FlatScaledInt8VectorFormatTests extends BaseBFloat16KnnVectorsFormatTestCase {

    @Override
    protected Codec getCodec() {
        return TestUtil.alwaysKnnVectorsFormat(new ES93FlatVectorFormat(DenseVectorFieldMapper.ElementType.SCALED_INT8, false));
    }

    public void testSearchWithVisitedLimit() {
        throw new AssumptionViolatedException("requires graph-based vector codec");
    }

    public void testSimpleOffHeapSize() throws IOException {
        float[] vector = randomVector(random().nextInt(12, 500));
        try (Directory dir = newDirectory(); IndexWriter w = new IndexWriter(dir, newIndexWriterConfig())) {
            Document doc = new Document();
            doc.add(new KnnFloatVectorField("f", vector, DOT_PRODUCT));
            w.addDocument(doc);
            w.commit();
            try (IndexReader reader = DirectoryReader.open(w)) {
                LeafReader r = getOnlyLeafReader(reader);
                if (r instanceof CodecReader codecReader) {
                    KnnVectorsReader knnVectorsReader = codecReader.getVectorReader();
                    if (knnVectorsReader instanceof PerFieldKnnVectorsFormat.FieldsReader fieldsReader) {
                        knnVectorsReader = fieldsReader.getFieldReader("f");
                    }
                    var fieldInfo = r.getFieldInfos().fieldInfo("f");
                    var offHeap = knnVectorsReader.getOffHeapByteSize(fieldInfo);
                    assertThat(offHeap, aMapWithSize(1));
                    long expectedBytes = (long) vector.length * ScaledInt8.BYTES_PER_DIMENSION + ScaledInt8.SCALE_BYTES;
                    assertThat(offHeap, hasEntry("vec", expectedBytes));
                }
            }
        }
    }

    /**
     * Vectors of very different magnitudes are written over several segments, some documents have no vector, and the
     * segments are then merged. Every vector must read back as its own encoding, which only holds when each vector
     * keeps its own scale through flush and merge.
     */
    public void testEachVectorKeepsItsScaleThroughFlushAndMerge() throws IOException {
        int dimensions = random().nextInt(1, 64);
        int numberOfDocuments = atLeast(200);
        float[][] vectors = new float[numberOfDocuments][];
        try (Directory dir = newDirectory(); IndexWriter w = new IndexWriter(dir, newIndexWriterConfig())) {
            for (int id = 0; id < numberOfDocuments; id++) {
                Document doc = new Document();
                doc.add(new StringField("id", Integer.toString(id), Field.Store.YES));
                if (random().nextInt(5) != 0) {
                    vectors[id] = randomVectorWithMagnitude(dimensions, (float) Math.pow(10, random().nextInt(-4, 5)));
                    doc.add(new KnnFloatVectorField("f", vectors[id], VectorSimilarityFunction.EUCLIDEAN));
                }
                w.addDocument(doc);
                if (random().nextInt(20) == 0) {
                    w.commit();
                }
            }
            w.commit();
            try (IndexReader reader = DirectoryReader.open(w)) {
                assertVectorsReadBackAsEncoded(reader, vectors, dimensions);
            }
            w.forceMerge(1);
            try (IndexReader reader = DirectoryReader.open(w)) {
                assertThat(reader.leaves().size(), equalTo(1));
                assertVectorsReadBackAsEncoded(reader, vectors, dimensions);
            }
        }
    }

    /**
     * With 4 dimensions a vector stored with its scale appended would be as long as a 4-dimension bfloat16 vector,
     * which scorers detect by byte length. This checks such vectors are still scored as scaled int8.
     */
    public void testFourDimensionVectorsAreScoredFromDecodedValues() throws IOException {
        float[][] vectors = {
            { 0.5f, -0.25f, 0.125f, 1f },
            { -100f, 20f, 3f, 0.5f },
            { 0.001f, 0.002f, -0.003f, 0.004f },
            { 7f, 7f, 7f, -7f } };
        try (Directory dir = newDirectory(); IndexWriter w = new IndexWriter(dir, newIndexWriterConfig())) {
            for (int id = 0; id < vectors.length; id++) {
                Document doc = new Document();
                doc.add(new StringField("id", Integer.toString(id), Field.Store.YES));
                doc.add(new KnnFloatVectorField("f", vectors[id], VectorSimilarityFunction.EUCLIDEAN));
                w.addDocument(doc);
            }
            w.forceMerge(1);
            try (IndexReader reader = DirectoryReader.open(w)) {
                LeafReader leafReader = getOnlyLeafReader(reader);
                FloatVectorValues vectorValues = leafReader.getFloatVectorValues("f");
                assertThat(vectorValues.getVectorByteLength(), equalTo(4));
                StoredFields storedFields = leafReader.storedFields();
                for (int id = 0; id < vectors.length; id++) {
                    float[] storedVector = ScaledInt8.truncate(vectors[id]);
                    TopDocs topDocs = leafReader.searchNearestVectors(
                        "f",
                        storedVector,
                        1,
                        AcceptDocs.fromLiveDocs(leafReader.getLiveDocs(), leafReader.maxDoc()),
                        Integer.MAX_VALUE
                    );
                    assertThat(topDocs.scoreDocs.length, equalTo(1));
                    assertThat(storedFields.document(topDocs.scoreDocs[0].doc).get("id"), equalTo(Integer.toString(id)));
                    assertThat(topDocs.scoreDocs[0].score, equalTo(1f));
                }
            }
        }
    }

    /**
     * A merge builds a graph with the ordinal to ordinal scorer supplier of the flat scorer, which reads the stored
     * bytes in place. Its scores, single and bulk, must match the similarity of the decoded vectors.
     */
    public void testScorerSupplierScoresPairsAsDecodedVectors() throws IOException {
        for (VectorSimilarityFunction similarityFunction : VectorSimilarityFunction.values()) {
            int dimensions = random().nextInt(1, 300);
            int numberOfDocuments = random().nextInt(2, 100);
            try (Directory dir = newDirectory(); IndexWriter w = new IndexWriter(dir, newIndexWriterConfig())) {
                for (int id = 0; id < numberOfDocuments; id++) {
                    Document doc = new Document();
                    doc.add(new KnnFloatVectorField("f", randomVector(dimensions), similarityFunction));
                    w.addDocument(doc);
                }
                w.forceMerge(1);
                try (IndexReader reader = DirectoryReader.open(w)) {
                    FloatVectorValues vectorValues = getOnlyLeafReader(reader).getFloatVectorValues("f");
                    assertThat(vectorValues.size(), equalTo(numberOfDocuments));
                    RandomVectorScorerSupplier supplier = ES93GenericFlatVectorScorer.INSTANCE.getRandomVectorScorerSupplier(
                        similarityFunction,
                        vectorValues.copy()
                    );
                    UpdateableRandomVectorScorer scorer = supplier.scorer();
                    int[] nodes = IntStream.range(0, numberOfDocuments).toArray();
                    float[] bulkScores = new float[numberOfDocuments];
                    for (int queryOrd = 0; queryOrd < numberOfDocuments; queryOrd++) {
                        float[] query = vectorValues.vectorValue(queryOrd).clone();
                        scorer.setScoringOrdinal(queryOrd);
                        scorer.bulkScore(nodes, bulkScores, numberOfDocuments);
                        for (int ord = 0; ord < numberOfDocuments; ord++) {
                            float expected = similarityFunction.compare(query, vectorValues.vectorValue(ord));
                            float delta = Math.max(1f, Math.abs(expected)) * 1e-5f;
                            String message = similarityFunction + " query " + queryOrd + " ord " + ord;
                            assertEquals(message, expected, scorer.score(ord), delta);
                            assertEquals(message + " bulk", expected, bulkScores[ord], delta);
                        }
                    }
                }
            }
        }
    }

    private static void assertVectorsReadBackAsEncoded(IndexReader reader, float[][] vectors, int dimensions) throws IOException {
        int numberOfVectorsRead = 0;
        for (LeafReaderContext context : reader.leaves()) {
            FloatVectorValues vectorValues = context.reader().getFloatVectorValues("f");
            if (vectorValues == null) {
                continue;
            }
            assertThat(vectorValues.getVectorByteLength(), equalTo(dimensions * ScaledInt8.BYTES_PER_DIMENSION));
            StoredFields storedFields = context.reader().storedFields();
            KnnVectorValues.DocIndexIterator iterator = vectorValues.iterator();
            for (int doc = iterator.nextDoc(); doc != NO_MORE_DOCS; doc = iterator.nextDoc()) {
                int id = Integer.parseInt(storedFields.document(doc).get("id"));
                assertNotNull("document " + id + " has no vector", vectors[id]);
                assertArrayEquals("document " + id, ScaledInt8.truncate(vectors[id]), vectorValues.vectorValue(iterator.index()), 0f);
                numberOfVectorsRead++;
            }
        }
        int numberOfVectorsIndexed = 0;
        for (float[] vector : vectors) {
            if (vector != null) {
                numberOfVectorsIndexed++;
            }
        }
        assertThat(numberOfVectorsRead, equalTo(numberOfVectorsIndexed));
    }

    private static float[] randomVectorWithMagnitude(int dimensions, float magnitude) {
        float[] vector = new float[dimensions];
        for (int i = 0; i < dimensions; i++) {
            vector[i] = (random().nextFloat() * 2 - 1) * magnitude;
        }
        return vector;
    }
}
