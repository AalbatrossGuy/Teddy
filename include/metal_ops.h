#ifndef METAL_OPS_H
#define METAL_OPS_H

#ifdef TEDDY_HAS_METAL

#include "status.h"
#include <stdint.h>
#include <stddef.h>

typedef struct TeddyMetalDevice TeddyMetalDevice;
typedef struct TeddyMetalBuffer TeddyMetalBuffer;

#define TEDDY_METAL_KERNELS_LIST(ITEM) \
  ITEM(MATH_ADD, "k_math_add") \
  ITEM(MATH_SUBTRACT, "k_math_subtract") \
  ITEM(MATH_SCALE, "k_math_scale") \
  ITEM(MATH_FILL, "k_math_fill") \
  ITEM(MATH_CLEAR, "k_math_clear") \
  ITEM(MATH_COPY, "k_math_copy") \
  ITEM(MATH_ACCUMULATE, "k_math_accumulate") \
  ITEM(ADD_BIAS, "k_add_bias") \
  ITEM(ADD_BIAS_GRADIENT, "k_add_bias_gradient") \
  ITEM(RELU_FORWARD, "k_relu_forward") \
  ITEM(RELU_BACKWARD, "k_relu_backward") \
  ITEM(SOFTMAX_FORWARD, "k_softmax_forward") \
  ITEM(CROSS_ENTROPY_FORWARD, "k_cross_entropy_forward") \
  ITEM(CROSS_ENTROPY_PREDICTED, "k_cross_entropy_predicted") \
  ITEM(CROSS_ENTROPY_EXPECTED, "k_cross_entropy_expected") \
  ITEM(PARAM_UPDATE, "k_param_update") \
  ITEM(SUM_OF_SQUARES_PARTIAL, "k_sum_of_squares_partial") \
  ITEM(SUM_OF_SQUARES_FINAL, "k_sum_of_squares_final") \
  ITEM(REORDER, "k_reorder") \
  ITEM(EMBEDDING_FORWARD, "k_embedding_forward") \
  ITEM(EMBEDDING_BACKWARD, "k_embedding_backward") \
  ITEM(RMS_NORM_FORWARD, "k_rms_norm_forward") \
  ITEM(RMS_NORM_BACKWARD, "k_rms_norm_backward") \
  ITEM(RELU_SQUARED_FORWARD, "k_relu_squared_forward") \
  ITEM(RELU_SQUARED_BACKWARD, "k_relu_squared_backward") \
  ITEM(ACCUMULATE_SCALED, "k_accumulate_scaled") \
  ITEM(ROPE, "k_rope") \
  ITEM(ATTENTION_SOFTMAX_FORWARD, "k_attention_softmax_forward") \
  ITEM(ATTENTION_SOFTMAX_BACKWARD, "k_attention_softmax_backward") \
  ITEM(ATTENTION_SOFTMAX_FORWARD_IN_PLACE, "k_attention_softmax_forward_in_place") \
  ITEM(ATTENTION_SOFTMAX_BACKWARD_IN_PLACE, "k_attention_softmax_backward_in_place") \
  ITEM(SOFTMAX_CROSS_ENTROPY_FORWARD, "k_softmax_cross_entropy_forward") \
  ITEM(SOFTMAX_CROSS_ENTROPY_BACKWARD, "k_softmax_cross_entropy_backward") \
  ITEM(DROPOUT, "k_dropout") \
  ITEM(ADAMW_UPDATE, "k_adamw_update") \
  ITEM(LINEAR_COMBINATION, "k_linear_combination") \
  ITEM(SCALE_BY_INVERSE_NORM, "k_scale_by_inverse_norm") \
  ITEM(SUM_OF_SQUARES_STORE, "k_sum_of_squares_store") \
  ITEM(DECODE_NORMALISE_ROW, "k_decode_normalise_row") \
  ITEM(DECODE_PROJECT, "k_decode_project") \
  ITEM(DECODE_PREPARE_HEADS, "k_decode_prepare_heads") \
  ITEM(DECODE_ATTEND, "k_decode_attend") \
  ITEM(DECODE_PRODUCT, "k_decode_product") \
  ITEM(DECODE_PRODUCT_ACCUMULATE, "k_decode_product_accumulate") \
  ITEM(DECODE_PRODUCT_SQUARED, "k_decode_product_squared")

typedef enum {
#define TEDDY_METAL_KERNEL_ENUM(id, name) TEDDY_METAL_KERNEL_##id,
  TEDDY_METAL_KERNELS_LIST(TEDDY_METAL_KERNEL_ENUM)
#undef TEDDY_METAL_KERNEL_ENUM
      TEDDY_METAL_KERNEL_COUNT
} TeddyMetalKernelId;

TeddyMetalDevice *teddy_metal_create(const char *shader_path, const char *math_mode);
void teddy_metal_destroy(TeddyMetalDevice *device);
const char *teddy_metal_device_name(TeddyMetalDevice *device);
uint64_t teddy_metal_working_set_size(TeddyMetalDevice *device);
TeddyMetalBuffer *teddy_metal_buffer_create(TeddyMetalDevice *device, size_t bytes, float **output_contents);
void teddy_metal_buffer_free(TeddyMetalDevice *device, TeddyMetalBuffer *buffer);
typedef struct TeddyMetalMatrix TeddyMetalMatrix;
TeddyMetalMatrix *teddy_metal_matrix_create(TeddyMetalDevice *device, TeddyMetalBuffer *buffer, size_t rows, size_t columns);
void teddy_metal_matrix_free(TeddyMetalMatrix *matrix);

typedef struct {
  TeddyMetalBuffer *output;
  TeddyMetalBuffer *left;
  TeddyMetalBuffer *right;
  size_t batch;
  size_t left_rows;
  size_t left_columns;
  size_t right_rows;
  size_t right_columns;
  size_t output_rows;
  size_t output_columns;
  int transpose_left;
  int transpose_right;
  int zero_output;
} TeddyMetalBatchedProduct;

void teddy_metal_batched_gemm(TeddyMetalDevice *device, const TeddyMetalBatchedProduct *product);
void teddy_metal_batched_forget_buffer(TeddyMetalDevice *device, TeddyMetalBuffer *buffer);
uint64_t teddy_metal_batched_eviction_count(TeddyMetalDevice *device);
void teddy_metal_gemm(TeddyMetalDevice *device, TeddyMetalMatrix *output, TeddyMetalMatrix *a, TeddyMetalMatrix *b, int transpose_a, int transpose_b, size_t m, size_t n, size_t k, int zero_output);
void teddy_metal_kernel_begin(TeddyMetalDevice *device, TeddyMetalKernelId kernel);
void teddy_metal_set_buffer(TeddyMetalDevice *device, size_t index, TeddyMetalBuffer *buffer);
void teddy_metal_set_bytes(TeddyMetalDevice *device, size_t index, const void *data, size_t size);
void teddy_metal_dispatch_1d(TeddyMetalDevice *device, size_t threads);
void teddy_metal_dispatch_threadgroups(TeddyMetalDevice *device, size_t groups, size_t threads_per_group);
void teddy_metal_step_begin(TeddyMetalDevice *device);
TeddyStatus teddy_metal_step_end(TeddyMetalDevice *device);
TeddyMetalBuffer *teddy_metal_reduction_buffer(TeddyMetalDevice *device, float **contents_out);
void teddy_metal_host_barrier(TeddyMetalDevice *device);
uint64_t teddy_metal_submitted_epoch(TeddyMetalDevice *device);
uint64_t teddy_metal_completed_epoch(TeddyMetalDevice *device);
uint64_t teddy_metal_accidental_barrier_count(TeddyMetalDevice *device);

#endif

#endif

