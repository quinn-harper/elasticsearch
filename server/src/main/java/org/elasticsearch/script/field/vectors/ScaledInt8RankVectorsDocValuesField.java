/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.script.field.vectors;

import org.apache.lucene.index.BinaryDocValues;
import org.apache.lucene.util.BytesRef;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.index.mapper.vectors.DenseVectorFieldMapper;
import org.elasticsearch.index.mapper.vectors.RankVectorsScriptDocValues;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Iterator;

/**
 * Script access to {@code scaled_int8} rank vectors. Each vector is held in binary doc values as its int8 values
 * followed by its little-endian float scale. Scripts see the decoded floats, so the vectors are exposed as
 * {@link FloatRankVectors} without the stored bytes: those are not float32 and must not be scored as such.
 */
public class ScaledInt8RankVectorsDocValuesField extends RankVectorsDocValuesField {

    private final BinaryDocValues input;
    private final BinaryDocValues magnitudes;
    private boolean decoded;
    private final int dims;
    private BytesRef value;
    private BytesRef magnitudesValue;
    private ScaledInt8VectorIterator vectorValues;
    private int numVectors;
    private final float[] buffer;

    public ScaledInt8RankVectorsDocValuesField(
        BinaryDocValues input,
        BinaryDocValues magnitudes,
        String name,
        DenseVectorFieldMapper.ElementType elementType,
        int dims
    ) {
        super(name, elementType);
        this.input = input;
        this.magnitudes = magnitudes;
        this.dims = dims;
        this.buffer = new float[dims];
    }

    /**
     * Returns the number of bytes one stored vector of {@code dims} dimensions takes.
     */
    public static int storedVectorBytes(int dims) {
        return dims * ScaledInt8.BYTES_PER_DIMENSION + ScaledInt8.SCALE_BYTES;
    }

    @Override
    public void setNextDocId(int docId) throws IOException {
        decoded = false;
        if (input.advanceExact(docId)) {
            boolean magnitudesFound = magnitudes.advanceExact(docId);
            assert magnitudesFound;

            value = input.binaryValue();
            assert value.length % storedVectorBytes(dims) == 0;
            numVectors = value.length / storedVectorBytes(dims);
            magnitudesValue = magnitudes.binaryValue();
            assert magnitudesValue.length == (Float.BYTES * numVectors);
        } else {
            value = null;
            magnitudesValue = null;
            numVectors = 0;
        }
    }

    @Override
    public RankVectorsScriptDocValues toScriptDocValues() {
        return new RankVectorsScriptDocValues(this, dims);
    }

    @Override
    public boolean isEmpty() {
        return value == null;
    }

    @Override
    public RankVectors get() {
        if (isEmpty()) {
            return RankVectors.EMPTY;
        }
        decodeVectorIfNecessary();
        return new FloatRankVectors(vectorValues, magnitudesValue, numVectors, dims);
    }

    @Override
    public RankVectors get(RankVectors defaultValue) {
        if (isEmpty()) {
            return defaultValue;
        }
        decodeVectorIfNecessary();
        return new FloatRankVectors(vectorValues, magnitudesValue, numVectors, dims);
    }

    @Override
    public RankVectors getInternal() {
        return get(null);
    }

    @Override
    public int size() {
        return value == null ? 0 : value.length / storedVectorBytes(dims);
    }

    private void decodeVectorIfNecessary() {
        if (decoded == false && value != null) {
            vectorValues = new ScaledInt8VectorIterator(value, buffer, numVectors);
            decoded = true;
        }
    }

    /**
     * Iterates over the vectors of one document, decoding each one into a shared buffer.
     */
    public static class ScaledInt8VectorIterator implements VectorIterator<float[]> {
        private final float[] buffer;
        private final ByteBuffer vectorValues;
        private final BytesRef vectorValueBytesRef;
        private final int size;
        private int idx = 0;

        public ScaledInt8VectorIterator(BytesRef vectorValues, float[] buffer, int size) {
            assert vectorValues.length == storedVectorBytes(buffer.length) * size;
            this.vectorValueBytesRef = vectorValues;
            this.vectorValues = ByteBuffer.wrap(vectorValues.bytes, vectorValues.offset, vectorValues.length)
                .order(ByteOrder.LITTLE_ENDIAN);
            this.size = size;
            this.buffer = buffer;
        }

        @Override
        public boolean hasNext() {
            return idx < size;
        }

        @Override
        public float[] next() {
            if (hasNext() == false) {
                throw new IllegalArgumentException("No more elements in the iterator");
            }
            int vectorStart = vectorValueBytesRef.offset + idx * storedVectorBytes(buffer.length);
            float scale = vectorValues.getFloat(vectorStart + buffer.length * ScaledInt8.BYTES_PER_DIMENSION);
            ScaledInt8.decode(vectorValueBytesRef.bytes, vectorStart, scale, buffer, 0, buffer.length);
            idx++;
            return buffer;
        }

        @Override
        public Iterator<float[]> copy() {
            return new ScaledInt8VectorIterator(vectorValueBytesRef, new float[buffer.length], size);
        }

        @Override
        public void reset() {
            idx = 0;
        }
    }
}
