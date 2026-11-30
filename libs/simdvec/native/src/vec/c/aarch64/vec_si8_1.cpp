/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

#include <stddef.h>
#include <arm_neon.h>
#include <algorithm>
#include "vec.h"
#include "vec_common.h"
#include "aarch64/aarch64_vec_common.h"

static inline float32x4_t dot_si8_vector(float32x4_t sum, float32x4_t d, float32x4_t q, float32x4_t factor) {
    return vfmaq_f32(sum, d, q);
}

static inline f32_t dot_si8_scalar(const int8_t d, const f32_t q, const f32_t factor) {
    return (f32_t)d * q;
}

static inline float32x4_t sqr_si8_vector(float32x4_t sum, float32x4_t d, float32x4_t q, float32x4_t factor) {
    float32x4_t diff = vfmsq_f32(q, d, factor);
    return vfmaq_f32(sum, diff, diff);
}

static inline f32_t sqr_si8_scalar(const int8_t d, const f32_t q, const f32_t factor) {
    f32_t diff = q - factor * (f32_t)d;
    return diff * diff;
}

template<
    float32x4_t(*vector_op)(float32x4_t, float32x4_t, float32x4_t, float32x4_t),
    f32_t(*scalar_op)(const int8_t, const f32_t, const f32_t)
>
static inline f32_t si8_inner(const int8_t* d, const f32_t* q, const f32_t factor, const int32_t elementCount) {
    constexpr int batches = 4;
    constexpr int elements = 8;
    constexpr int stride = elements * batches;

    const float32x4_t factors = vdupq_n_f32(factor);
    float32x4_t sums[2 * batches];
    apply_indexed<2 * batches>([&](auto I) {
        sums[I] = vdupq_n_f32(0.0f);
    });

    int i = 0;
    for (; i < (elementCount & ~(stride - 1)); i += stride) {
        apply_indexed<batches>([&](auto J) {
            const int16x8_t widened = vmovl_s8(vld1_s8(d + i + J * elements));
            const float32x4_t low = vcvtq_f32_s32(vmovl_s16(vget_low_s16(widened)));
            const float32x4_t high = vcvtq_f32_s32(vmovl_s16(vget_high_s16(widened)));
            sums[2 * J] = vector_op(sums[2 * J], low, vld1q_f32(q + i + J * elements), factors);
            sums[2 * J + 1] = vector_op(sums[2 * J + 1], high, vld1q_f32(q + i + J * elements + 4), factors);
        });
    }

    float32x4_t total = tree_reduce<2 * batches, float32x4_t, vaddq_f32>(sums);
    f32_t result = vaddvq_f32(total);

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
