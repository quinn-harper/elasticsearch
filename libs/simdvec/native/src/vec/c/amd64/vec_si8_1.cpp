/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include "vec.h"
#include "vec_common.h"
#include "amd64/amd64_vec_common.h"

static inline __m256 load_si8(const int8_t* ptr) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)ptr)));
}

static inline __m256 dot_si8_vector(const __m256 sum, const __m256 d, const __m256 q, const __m256 factor) {
    return _mm256_fmadd_ps(d, q, sum);
}

static inline f32_t dot_si8_scalar(const int8_t d, const f32_t q, const f32_t factor) {
    return (f32_t)d * q;
}

static inline __m256 sqr_si8_vector(const __m256 sum, const __m256 d, const __m256 q, const __m256 factor) {
    __m256 diff = _mm256_fnmadd_ps(d, factor, q);
    return _mm256_fmadd_ps(diff, diff, sum);
}

static inline f32_t sqr_si8_scalar(const int8_t d, const f32_t q, const f32_t factor) {
    f32_t diff = q - factor * (f32_t)d;
    return diff * diff;
}

template<
    __m256(*vector_op)(const __m256, const __m256, const __m256, const __m256),
    f32_t(*scalar_op)(const int8_t, const f32_t, const f32_t)
>
static inline f32_t si8_inner(const int8_t* d, const f32_t* q, const f32_t factor, const int32_t elementCount) {
    constexpr int batches = 4;
    constexpr int elements = sizeof(__m256) / sizeof(f32_t);
    constexpr int stride = elements * batches;

    const __m256 factors = _mm256_set1_ps(factor);
    __m256 sums[batches];
    apply_indexed<batches>([&](auto I) {
        sums[I] = _mm256_setzero_ps();
    });

    int i = 0;
    for (; i < (elementCount & ~(stride - 1)); i += stride) {
        apply_indexed<batches>([&](auto I) {
            sums[I] = vector_op(sums[I], load_si8(d + i + I * elements), _mm256_loadu_ps(q + i + I * elements), factors);
        });
    }

    __m256 total_sum = tree_reduce<batches, __m256, _mm256_add_ps>(sums);
    f32_t result = mm256_reduce_ps<_mm_add_ps>(total_sum);

    for (; i < elementCount; ++i) {
        result += scalar_op(d[i], q[i], factor);
    }

    return result;
}

EXPORT f32_t vec_dotDsi8Qf32(const int8_t* d, const f32_t* q, const int32_t elementCount) {
    return si8_inner<dot_si8_vector, dot_si8_scalar>(d, q, 0.0f, elementCount);
}

EXPORT void vec_dotDsi8Qf32_bulk_sparse(
    const void* const* addresses,
    const f32_t* query,
    const int32_t length,
    const int32_t count,
    f32_t* results
) {
    for (int c = 0; c < count; c++) {
        results[c] = si8_inner<dot_si8_vector, dot_si8_scalar>((const int8_t*)addresses[c], query, 0.0f, length);
    }
}

EXPORT f32_t vec_sqrDsi8Qf32(const int8_t* d, const f32_t* q, const f32_t factor, const int32_t elementCount) {
    return si8_inner<sqr_si8_vector, sqr_si8_scalar>(d, q, factor, elementCount);
}

EXPORT void vec_sqrDsi8Qf32_bulk_sparse(
    const void* const* addresses,
    const f32_t* query,
    const f32_t* factors,
    const int32_t length,
    const int32_t count,
    f32_t* results
) {
    for (int c = 0; c < count; c++) {
        results[c] = si8_inner<sqr_si8_vector, sqr_si8_scalar>((const int8_t*)addresses[c], query, factors[c], length);
    }
}
