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

import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.hnsw.FlatVectorsWriter;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.SegmentWriteState;
import org.elasticsearch.index.codec.vectors.DirectIOCapableFlatVectorsFormat;
import org.elasticsearch.index.codec.vectors.ScaledInt8;

import java.io.IOException;

/**
 * Flat vectors format that stores float vectors as scaled int8, see {@link ScaledInt8}. Vectors are read back as
 * floats, so the loss of precision happens once, at write time.
 * <p>
 * The data of a field is laid out as all the int8 vectors, one byte per dimension, followed by one trailer per
 * vector: a little-endian float scale. The trailers are kept out of the vectors so that the byte length of a stored
 * vector is its number of dimensions. Scorers tell the stored width of float vectors apart by that length, and a
 * vector with its scale appended would be as long as a bfloat16 vector of 4 dimensions.
 */
public final class ES97ScaledInt8FlatVectorsFormat extends DirectIOCapableFlatVectorsFormat {

    static final String NAME = "ES97ScaledInt8FlatVectorsFormat";
    static final String META_CODEC_NAME = "ES97ScaledInt8FlatVectorsFormatMeta";
    static final String VECTOR_DATA_CODEC_NAME = "ES97ScaledInt8FlatVectorsFormatData";
    static final String META_EXTENSION = "vemf";
    static final String VECTOR_DATA_EXTENSION = "vec";

    public static final int VERSION_START = 0;
    public static final int VERSION_CURRENT = VERSION_START;

    static final int DIRECT_MONOTONIC_BLOCK_SHIFT = 16;
    private final FlatVectorsScorer vectorsScorer;

    public ES97ScaledInt8FlatVectorsFormat(FlatVectorsScorer vectorsScorer) {
        super(NAME);
        this.vectorsScorer = vectorsScorer;
    }

    @Override
    public FlatVectorsScorer flatVectorsScorer() {
        return vectorsScorer;
    }

    @Override
    protected FlatVectorsWriter createWriter(SegmentWriteState state) throws IOException {
        return new ES97ScaledInt8FlatVectorsWriter(state, vectorsScorer);
    }

    @Override
    protected FlatVectorsReader createReader(SegmentReadState state) throws IOException {
        return new ES97ScaledInt8FlatVectorsReader(state, vectorsScorer);
    }
}
