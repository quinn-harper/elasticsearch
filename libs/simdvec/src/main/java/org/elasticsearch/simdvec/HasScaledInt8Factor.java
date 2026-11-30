/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

import java.io.IOException;

/**
 * Implemented by float vector values that are stored as one signed byte per dimension plus one factor per vector,
 * where a float value is the factor times its byte. The bytes are reached through the index slice of the values.
 * The factor is stored apart from the bytes, so scorers that work on the stored bytes need this to finish a score.
 */
public interface HasScaledInt8Factor {

    /**
     * Returns the factor that each stored byte of the vector with the given ordinal is multiplied by to give its float value.
     */
    float factor(int ord) throws IOException;
}
