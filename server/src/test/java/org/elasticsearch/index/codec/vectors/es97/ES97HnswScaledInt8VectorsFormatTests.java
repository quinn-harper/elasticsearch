/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.es97;

import org.apache.lucene.codecs.KnnVectorsFormat;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.store.Directory;
import org.apache.lucene.tests.util.TestUtil;
import org.elasticsearch.index.codec.vectors.BaseHnswBFloat16VectorsFormatTestCase;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.index.codec.vectors.es93.ES93HnswVectorsFormat;
import org.elasticsearch.index.mapper.vectors.DenseVectorFieldMapper;

import java.io.IOException;
import java.util.Locale;
import java.util.concurrent.ExecutorService;

import static java.lang.String.format;
import static org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat.DEFAULT_BEAM_WIDTH;
import static org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat.DEFAULT_MAX_CONN;
import static org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat.DEFAULT_NUM_MERGE_WORKER;
import static org.hamcrest.Matchers.aMapWithSize;
import static org.hamcrest.Matchers.allOf;
import static org.hamcrest.Matchers.hasEntry;
import static org.hamcrest.Matchers.hasToString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.oneOf;

/**
 * Tests the HNSW format with {@code scaled_int8} raw vectors. See {@link ES97FlatScaledInt8VectorFormatTests} for
 * why the bfloat16 base class is the right one to extend.
 */
public class ES97HnswScaledInt8VectorsFormatTests extends BaseHnswBFloat16VectorsFormatTestCase {

    @Override
    protected KnnVectorsFormat createFormat() {
        return createFormat(DEFAULT_MAX_CONN, DEFAULT_BEAM_WIDTH);
    }

    @Override
    protected KnnVectorsFormat createFormat(int maxConn, int beamWidth) {
        return createFormat(maxConn, beamWidth, DEFAULT_NUM_MERGE_WORKER, null);
    }

    @Override
    protected KnnVectorsFormat createFormat(int maxConn, int beamWidth, int numMergeWorkers, ExecutorService service) {
        return createFormat(maxConn, beamWidth, numMergeWorkers, service, random().nextInt(1, 20));
    }

    private static KnnVectorsFormat createFormat(
        int maxConn,
        int beamWidth,
        int numMergeWorkers,
        ExecutorService service,
        int hnswGraphThreshold
    ) {
        return new ES93HnswVectorsFormat(
            maxConn,
            beamWidth,
            DenseVectorFieldMapper.ElementType.SCALED_INT8,
            numMergeWorkers,
            service,
            hnswGraphThreshold,
            false
        );
    }

    public void testToString() {
        int hnswGraphThreshold = random().nextInt(1, 1001);
        String expected =
            "ES93HnswVectorsFormat(name=ES93HnswVectorsFormat, maxConn=10, beamWidth=20, hnswGraphThreshold=%s, flatVectorFormat=%s)";
        expected = format(
            Locale.ROOT,
            expected,
            hnswGraphThreshold,
            "ES93GenericFlatVectorsFormat(name=ES93GenericFlatVectorsFormat, format=%s, useDirectIO=false, onDiskMerge=false)"
        );
        expected = format(
            Locale.ROOT,
            expected,
            "ES97ScaledInt8FlatVectorsFormat(name=ES97ScaledInt8FlatVectorsFormat, "
                + "flatVectorScorer=ES93GenericFlatVectorScorer(delegate=%s))"
        );
        String defaultScorer = format(Locale.ROOT, expected, "ESDefaultFlatVectorScorer(delegate=DefaultFlatVectorScorer())");
        String memSegScorer = format(Locale.ROOT, expected, "ESDefaultFlatVectorScorer(delegate=Lucene99MemorySegmentFlatVectorsScorer())");
        String nativeScorer = format(Locale.ROOT, expected, "PanamaFlatVectorScorer()");

        KnnVectorsFormat format = createFormat(10, 20, 1, null, hnswGraphThreshold);
        assertThat(format, hasToString(is(oneOf(defaultScorer, memSegScorer, nativeScorer))));
    }

    public void testSimpleOffHeapSize() throws IOException {
        float[] vector = randomVector(random().nextInt(12, 500));
        var format = createFormat(DEFAULT_MAX_CONN, DEFAULT_BEAM_WIDTH, DEFAULT_NUM_MERGE_WORKER, null, 0);
        IndexWriterConfig config = newIndexWriterConfig().setCodec(TestUtil.alwaysKnnVectorsFormat(format));
        long expectedVectorBytes = (long) vector.length * ScaledInt8.BYTES_PER_DIMENSION + ScaledInt8.SCALE_BYTES;
        try (Directory dir = newDirectory()) {
            testSimpleOffHeapSize(dir, config, vector, allOf(aMapWithSize(2), hasEntry("vec", expectedVectorBytes), hasEntry("vex", 1L)));
        }
    }
}
