/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.es97;

import org.apache.lucene.index.FloatVectorValues;
import org.elasticsearch.index.codec.vectors.ScaledInt8;
import org.elasticsearch.simdvec.HasScaledInt8Factor;

import java.io.IOException;

/**
 * Float vector values that are stored as scaled int8. The stored bytes and scale are exposed so that a merge can
 * copy them without decoding and encoding each vector again.
 */
public abstract class ScaledInt8VectorValues extends FloatVectorValues implements HasScaledInt8Factor {
    /**
     * Returns the stored int8 values of the vector with the given ordinal.
     */
    public abstract byte[] quantizedVectorBytes(int targetOrd) throws IOException;

    /**
     * Returns the scale of the vector with the given ordinal.
     */
    public abstract float scale(int targetOrd) throws IOException;

    @Override
    public float factor(int ord) throws IOException {
        return scale(ord) / ScaledInt8.MAX_QUANTIZED_VALUE;
    }
}
