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

import org.apache.lucene.codecs.CodecUtil;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.KnnVectorsWriter;
import org.apache.lucene.codecs.hnsw.FlatFieldVectorsWriter;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.hnsw.FlatVectorsWriter;
import org.apache.lucene.codecs.lucene95.OrdToDocDISIReaderConfiguration;
import org.apache.lucene.index.DocIDMerger;
import org.apache.lucene.index.DocsWithFieldSet;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexFileNames;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.MergeState;
import org.apache.lucene.index.SegmentWriteState;
import org.apache.lucene.index.Sorter;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.search.VectorScorer;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.util.ArrayUtil;
import org.apache.lucene.util.MathUtil;
import org.apache.lucene.util.RamUsageEstimator;
import org.elasticsearch.core.IOUtils;
import org.elasticsearch.core.SuppressForbidden;
import org.elasticsearch.index.codec.vectors.ScaledInt8;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import static org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
import static org.elasticsearch.index.codec.vectors.es97.ES97ScaledInt8FlatVectorsFormat.DIRECT_MONOTONIC_BLOCK_SHIFT;

/**
 * Writer for {@link ES97ScaledInt8FlatVectorsFormat}. Float vectors are encoded as scaled int8 on flush.
 * <p>
 * A merge streams its source vectors twice: once to write the int8 vectors and once to write the trailers that follow
 * them, the scale of each vector. This keeps the trailers off the heap and needs no temp file, so the merge writes
 * straight to the final data file as the other raw flat writers do. When every source segment already holds scaled
 * int8 vectors, the stored bytes and trailers are copied as they are, and the second pass reads only the trailers.
 */
@SuppressForbidden(reason = "Lucene classes")
public final class ES97ScaledInt8FlatVectorsWriter extends FlatVectorsWriter {

    private static final int PAGE_SIZE = 0x1000;
    private static final long SHALLOW_RAM_BYTES_USED = RamUsageEstimator.shallowSizeOfInstance(ES97ScaledInt8FlatVectorsWriter.class);

    private final SegmentWriteState segmentWriteState;
    private final IndexOutput meta, vectorData;

    private final List<FieldWriter<?>> fields = new ArrayList<>();
    private boolean finished;

    public ES97ScaledInt8FlatVectorsWriter(SegmentWriteState state, FlatVectorsScorer scorer) throws IOException {
        super(scorer);
        segmentWriteState = state;
        String metaFileName = IndexFileNames.segmentFileName(
            state.segmentInfo.name,
            state.segmentSuffix,
            ES97ScaledInt8FlatVectorsFormat.META_EXTENSION
        );

        String vectorDataFileName = IndexFileNames.segmentFileName(
            state.segmentInfo.name,
            state.segmentSuffix,
            ES97ScaledInt8FlatVectorsFormat.VECTOR_DATA_EXTENSION
        );

        try {
            meta = state.directory.createOutput(metaFileName, state.context);
            vectorData = state.directory.createOutput(vectorDataFileName, state.context);

            CodecUtil.writeIndexHeader(
                meta,
                ES97ScaledInt8FlatVectorsFormat.META_CODEC_NAME,
                ES97ScaledInt8FlatVectorsFormat.VERSION_CURRENT,
                state.segmentInfo.getId(),
                state.segmentSuffix
            );
            CodecUtil.writeIndexHeader(
                vectorData,
                ES97ScaledInt8FlatVectorsFormat.VECTOR_DATA_CODEC_NAME,
                ES97ScaledInt8FlatVectorsFormat.VERSION_CURRENT,
                state.segmentInfo.getId(),
                state.segmentSuffix
            );
        } catch (Throwable t) {
            IOUtils.closeWhileHandlingException(this);
            throw t;
        }
    }

    @Override
    public FlatFieldVectorsWriter<?> addField(FieldInfo fieldInfo) throws IOException {
        FieldWriter<?> newField = FieldWriter.create(fieldInfo);
        fields.add(newField);
        return newField;
    }

    @Override
    public void flush(int maxDoc, Sorter.DocMap sortMap) throws IOException {
        for (FieldWriter<?> field : fields) {
            if (sortMap == null) {
                writeField(field, maxDoc);
            } else {
                writeSortingField(field, maxDoc, sortMap);
            }
            field.finish();
        }
    }

    @Override
    public void finish() throws IOException {
        if (finished) {
            throw new IllegalStateException("already finished");
        }
        finished = true;
        if (meta != null) {
            meta.writeInt(-1);
            CodecUtil.writeFooter(meta);
        }
        if (vectorData != null) {
            CodecUtil.writeFooter(vectorData);
        }
    }

    @Override
    public long ramBytesUsed() {
        long total = SHALLOW_RAM_BYTES_USED;
        for (FieldWriter<?> field : fields) {
            total += field.ramBytesUsed();
        }
        return total;
    }

    private long alignVectorData(IndexOutput out, int dims) throws IOException {
        int vectorBytes = dims * ScaledInt8.BYTES_PER_DIMENSION;
        int bestAlignment = (int) MathUtil.gcd(PAGE_SIZE, vectorBytes);
        return out.alignFilePointer(bestAlignment);
    }

    private static void requireFloatEncoding(FieldInfo fieldInfo) {
        if (fieldInfo.getVectorEncoding() != VectorEncoding.FLOAT32) {
            throw new IllegalStateException("Incorrect encoding for field " + fieldInfo.name + ": " + fieldInfo.getVectorEncoding());
        }
    }

    private void writeField(FieldWriter<?> fieldData, int maxDoc) throws IOException {
        requireFloatEncoding(fieldData.fieldInfo);
        int numberOfVectors = fieldData.vectors.size();
        float[] scales = new float[numberOfVectors];
        byte[] buffer = new byte[fieldData.dim * ScaledInt8.BYTES_PER_DIMENSION];

        long vectorDataOffset = alignVectorData(vectorData, fieldData.dim);
        for (int ordinal = 0; ordinal < numberOfVectors; ordinal++) {
            float[] vector = (float[]) fieldData.vectors.get(ordinal);
            scales[ordinal] = ScaledInt8.encode(vector, buffer);
            vectorData.writeBytes(buffer, buffer.length);
        }
        long vectorDataLength = vectorData.getFilePointer() - vectorDataOffset;
        long trailersOffset = writeTrailers(scales);

        writeMeta(fieldData.fieldInfo, maxDoc, vectorDataOffset, vectorDataLength, trailersOffset, fieldData.docsWithField);
    }

    private void writeSortingField(FieldWriter<?> fieldData, int maxDoc, Sorter.DocMap sortMap) throws IOException {
        requireFloatEncoding(fieldData.fieldInfo);
        final int[] newOrdToOldOrd = new int[fieldData.docsWithField.cardinality()];

        DocsWithFieldSet newDocsWithField = new DocsWithFieldSet();
        mapOldOrdToNewOrd(fieldData.docsWithField, sortMap, null, newOrdToOldOrd, newDocsWithField);

        float[] scales = new float[newOrdToOldOrd.length];
        byte[] buffer = new byte[fieldData.dim * ScaledInt8.BYTES_PER_DIMENSION];

        long vectorDataOffset = alignVectorData(vectorData, fieldData.dim);
        for (int newOrdinal = 0; newOrdinal < newOrdToOldOrd.length; newOrdinal++) {
            float[] vector = (float[]) fieldData.vectors.get(newOrdToOldOrd[newOrdinal]);
            scales[newOrdinal] = ScaledInt8.encode(vector, buffer);
            vectorData.writeBytes(buffer, buffer.length);
        }
        long vectorDataLength = vectorData.getFilePointer() - vectorDataOffset;
        long trailersOffset = writeTrailers(scales);

        writeMeta(fieldData.fieldInfo, maxDoc, vectorDataOffset, vectorDataLength, trailersOffset, newDocsWithField);
    }

    /**
     * Writes the trailer of each vector: its scale.
     *
     * @return the offset of the first trailer
     */
    private long writeTrailers(float[] scales) throws IOException {
        long trailersOffset = vectorData.getFilePointer();
        for (float scale : scales) {
            vectorData.writeInt(Float.floatToIntBits(scale));
        }
        return trailersOffset;
    }

    @Override
    public void mergeOneFlatVectorField(FieldInfo fieldInfo, MergeState mergeState) throws IOException {
        requireFloatEncoding(fieldInfo);
        long vectorDataOffset = alignVectorData(vectorData, fieldInfo.getVectorDimension());
        DocsWithFieldSet docsWithField = writeMergedVectors(vectorData, mergeFloatVectorValues(fieldInfo, mergeState));
        long vectorDataLength = vectorData.getFilePointer() - vectorDataOffset;

        long trailersOffset = vectorData.getFilePointer();
        int numberOfTrailers = writeMergedTrailers(vectorData, mergeFloatVectorValues(fieldInfo, mergeState));
        if (numberOfTrailers != docsWithField.cardinality()) {
            throw new IllegalStateException(
                "Wrote "
                    + docsWithField.cardinality()
                    + " vectors but "
                    + numberOfTrailers
                    + " trailers when merging field "
                    + fieldInfo.name
            );
        }
        writeMeta(fieldInfo, segmentWriteState.segmentInfo.maxDoc(), vectorDataOffset, vectorDataLength, trailersOffset, docsWithField);
    }

    private void writeMeta(
        FieldInfo field,
        int maxDoc,
        long vectorDataOffset,
        long vectorDataLength,
        long trailersOffset,
        DocsWithFieldSet docsWithField
    ) throws IOException {
        meta.writeInt(field.number);
        meta.writeInt(field.getVectorEncoding().ordinal());
        meta.writeInt(field.getVectorSimilarityFunction().ordinal());
        meta.writeVLong(vectorDataOffset);
        meta.writeVLong(vectorDataLength);
        meta.writeVLong(trailersOffset);
        meta.writeVInt(field.getVectorDimension());

        int count = docsWithField.cardinality();
        meta.writeInt(count);
        OrdToDocDISIReaderConfiguration.writeStoredMeta(DIRECT_MONOTONIC_BLOCK_SHIFT, meta, vectorData, count, maxDoc, docsWithField);
    }

    /**
     * Writes the int8 values of the merged vectors to the output and returns the set of documents that have a vector.
     */
    private static DocsWithFieldSet writeMergedVectors(IndexOutput output, FloatVectorValues floatVectorValues) throws IOException {
        DocsWithFieldSet docsWithField = new DocsWithFieldSet();
        KnnVectorValues.DocIndexIterator iter = floatVectorValues.iterator();
        if (floatVectorValues instanceof ScaledInt8VectorValues scaledInt8Values) {
            for (int docV = iter.nextDoc(); docV != NO_MORE_DOCS; docV = iter.nextDoc()) {
                byte[] value = scaledInt8Values.quantizedVectorBytes(iter.index());
                output.writeBytes(value, value.length);
                docsWithField.add(docV);
            }
        } else {
            byte[] buffer = new byte[floatVectorValues.dimension() * ScaledInt8.BYTES_PER_DIMENSION];
            for (int docV = iter.nextDoc(); docV != NO_MORE_DOCS; docV = iter.nextDoc()) {
                float[] value = floatVectorValues.vectorValue(iter.index());
                ScaledInt8.encode(value, buffer);
                output.writeBytes(buffer, buffer.length);
                docsWithField.add(docV);
            }
        }
        return docsWithField;
    }

    /**
     * Writes the trailers of the merged vectors to the output, in the order {@link #writeMergedVectors} wrote the
     * vectors, and returns how many were written. A trailer is the scale of the vector.
     */
    private static int writeMergedTrailers(IndexOutput output, FloatVectorValues floatVectorValues) throws IOException {
        int numberOfTrailers = 0;
        KnnVectorValues.DocIndexIterator iter = floatVectorValues.iterator();
        if (floatVectorValues instanceof ScaledInt8VectorValues scaledInt8Values) {
            for (int docV = iter.nextDoc(); docV != NO_MORE_DOCS; docV = iter.nextDoc()) {
                output.writeInt(Float.floatToIntBits(scaledInt8Values.scale(iter.index())));
                numberOfTrailers++;
            }
        } else {
            for (int docV = iter.nextDoc(); docV != NO_MORE_DOCS; docV = iter.nextDoc()) {
                output.writeInt(Float.floatToIntBits(ScaledInt8.scaleOf(floatVectorValues.vectorValue(iter.index()))));
                numberOfTrailers++;
            }
        }
        return numberOfTrailers;
    }

    @Override
    public void close() throws IOException {
        IOUtils.close(meta, vectorData);
    }

    private static FloatVectorValues mergeFloatVectorValues(FieldInfo fieldInfo, MergeState mergeState) throws IOException {
        List<MergedScaledInt8VectorValues.ScaledInt8VectorValuesSub> scaledInt8Subs = tryMergeScaledInt8VectorValues(
            mergeState.knnVectorsReaders,
            mergeState.docMaps,
            fieldInfo,
            mergeState.fieldInfos
        );
        return scaledInt8Subs != null
            ? new MergedScaledInt8VectorValues(scaledInt8Subs, mergeState)
            : MergedVectorValues.mergeFloatVectorValues(fieldInfo, mergeState);
    }

    private static List<MergedScaledInt8VectorValues.ScaledInt8VectorValuesSub> tryMergeScaledInt8VectorValues(
        KnnVectorsReader[] knnVectorsReaders,
        MergeState.DocMap[] docMaps,
        FieldInfo mergingField,
        FieldInfos[] sourceFieldInfos
    ) throws IOException {
        List<MergedScaledInt8VectorValues.ScaledInt8VectorValuesSub> subs = new ArrayList<>();
        for (int i = 0; i < knnVectorsReaders.length; i++) {
            FieldInfos sourceFieldInfo = sourceFieldInfos[i];
            if (KnnVectorsWriter.MergedVectorValues.hasVectorValues(sourceFieldInfo, mergingField.name) == false) {
                continue;
            }
            KnnVectorsReader reader = knnVectorsReaders[i];
            if (reader != null) {
                FloatVectorValues values = reader.getFloatVectorValues(mergingField.name);
                if (values instanceof ScaledInt8VectorValues scaledInt8Values) {
                    subs.add(new MergedScaledInt8VectorValues.ScaledInt8VectorValuesSub(docMaps[i], scaledInt8Values));
                } else if (values != null) {
                    return null;
                }
            }
        }
        return subs;
    }

    static class MergedScaledInt8VectorValues extends ScaledInt8VectorValues {

        static class ScaledInt8VectorValuesSub extends DocIDMerger.Sub {
            final ScaledInt8VectorValues values;
            final KnnVectorValues.DocIndexIterator iterator;

            ScaledInt8VectorValuesSub(MergeState.DocMap docMap, ScaledInt8VectorValues values) {
                super(docMap);
                this.values = values;
                this.iterator = values.iterator();
                assert iterator.docID() == -1;
            }

            @Override
            public int nextDoc() throws IOException {
                return iterator.nextDoc();
            }

            public int index() {
                return iterator.index();
            }
        }

        private final List<ScaledInt8VectorValuesSub> subs;
        private final DocIDMerger<ScaledInt8VectorValuesSub> docIdMerger;
        private final int size;
        private int docId = -1;
        private int lastOrd = -1;
        ScaledInt8VectorValuesSub current;

        MergedScaledInt8VectorValues(List<ScaledInt8VectorValuesSub> subs, MergeState mergeState) throws IOException {
            this.subs = subs;
            docIdMerger = DocIDMerger.of(subs, mergeState.needsIndexSort);
            int totalSize = 0;
            for (ScaledInt8VectorValuesSub sub : subs) {
                totalSize += sub.values.size();
            }
            size = totalSize;
        }

        @Override
        public DocIndexIterator iterator() {
            return new DocIndexIterator() {
                private int index = -1;

                @Override
                public int docID() {
                    return docId;
                }

                @Override
                public int index() {
                    return index;
                }

                @Override
                public int nextDoc() throws IOException {
                    current = docIdMerger.next();
                    if (current == null) {
                        docId = NO_MORE_DOCS;
                        index = NO_MORE_DOCS;
                    } else {
                        docId = current.mappedDocID;
                        ++lastOrd;
                        ++index;
                    }
                    return docId;
                }

                @Override
                public int advance(int target) throws IOException {
                    throw new UnsupportedOperationException();
                }

                @Override
                public long cost() {
                    return size;
                }
            };
        }

        private void requireCurrentOrdinal(int ord) {
            if (ord != lastOrd) {
                throw new IllegalStateException(
                    "only supports forward iteration with a single iterator: ord=" + ord + ", lastOrd=" + lastOrd
                );
            }
        }

        @Override
        public float[] vectorValue(int ord) throws IOException {
            requireCurrentOrdinal(ord);
            return current.values.vectorValue(current.index());
        }

        @Override
        public byte[] quantizedVectorBytes(int ord) throws IOException {
            requireCurrentOrdinal(ord);
            return current.values.quantizedVectorBytes(current.index());
        }

        @Override
        public float scale(int ord) throws IOException {
            requireCurrentOrdinal(ord);
            return current.values.scale(current.index());
        }

        @Override
        public int size() {
            return size;
        }

        @Override
        public int dimension() {
            return subs.get(0).values.dimension();
        }

        @Override
        public int ordToDoc(int ord) {
            throw new UnsupportedOperationException();
        }

        @Override
        public VectorScorer scorer(float[] target) {
            throw new UnsupportedOperationException();
        }

        @Override
        public FloatVectorValues copy() {
            throw new UnsupportedOperationException();
        }
    }

    private abstract static class FieldWriter<T> extends FlatFieldVectorsWriter<T> {
        private static final long SHALLOW_RAM_BYTES_USED = RamUsageEstimator.shallowSizeOfInstance(FieldWriter.class);
        private final FieldInfo fieldInfo;
        private final int dim;
        private final DocsWithFieldSet docsWithField;
        private final List<T> vectors;
        private boolean finished;

        private int lastDocID = -1;

        static FieldWriter<?> create(FieldInfo fieldInfo) {
            int dim = fieldInfo.getVectorDimension();
            return switch (fieldInfo.getVectorEncoding()) {
                case FLOAT32 -> new ES97ScaledInt8FlatVectorsWriter.FieldWriter<float[]>(fieldInfo) {
                    @Override
                    public float[] copyValue(float[] value) {
                        return ArrayUtil.copyOfSubArray(value, 0, dim);
                    }
                };
                case BYTE -> throw new IllegalStateException("Incorrect encoding for field " + fieldInfo.name + ": " + VectorEncoding.BYTE);
            };
        }

        FieldWriter(FieldInfo fieldInfo) {
            super();
            this.fieldInfo = fieldInfo;
            this.dim = fieldInfo.getVectorDimension();
            this.docsWithField = new DocsWithFieldSet();
            vectors = new ArrayList<>();
        }

        @Override
        public void addValue(int docID, T vectorValue) throws IOException {
            if (finished) {
                throw new IllegalStateException("already finished, cannot add more values");
            }
            if (docID == lastDocID) {
                throw new IllegalArgumentException(
                    "VectorValuesField \""
                        + fieldInfo.name
                        + "\" appears more than once in this document (only one value is allowed per field)"
                );
            }
            assert docID > lastDocID;
            T copy = copyValue(vectorValue);
            docsWithField.add(docID);
            vectors.add(copy);
            lastDocID = docID;
        }

        @Override
        public long ramBytesUsed() {
            long size = SHALLOW_RAM_BYTES_USED;
            if (vectors.isEmpty()) return size;

            int inputVectorByteSize = fieldInfo.getVectorEncoding().byteSize;

            return size + docsWithField.ramBytesUsed() + (long) vectors.size() * (RamUsageEstimator.NUM_BYTES_OBJECT_REF
                + RamUsageEstimator.NUM_BYTES_ARRAY_HEADER) + (long) vectors.size() * fieldInfo.getVectorDimension() * inputVectorByteSize;
        }

        @Override
        public List<T> getVectors() {
            return vectors;
        }

        @Override
        public DocsWithFieldSet getDocsWithFieldSet() {
            return docsWithField;
        }

        @Override
        public void finish() throws IOException {
            if (finished) {
                return;
            }
            this.finished = true;
        }

        @Override
        public boolean isFinished() {
            return finished;
        }
    }
}
