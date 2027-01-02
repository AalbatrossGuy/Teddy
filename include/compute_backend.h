#ifndef COMPUTE_BACKEND_H
#define COMPUTE_BACKEND_H

#include "status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define BYTES_PER_GB 1e9

typedef struct Tensor Tensor ;
typedef enum { CPU, METAL } DeviceType ;

typedef struct {
  uint64_t seed;
  uint64_t step;
  uint64_t node;
  uint32_t drop_threshold;
  float keep_scale;
} DropoutMask; // reduces overfitting

typedef struct {
  float step_size;
  float decay;
  float beta_1;
  float beta_2;
  float epsilon;
} AdamW; // https://www.mdpi.com/1999-4893/18/5/268

typedef struct ComputeOperations {
  const char *name;
  TeddyStatus (*tensor_alloc) (void *device, Tensor *tensor);
  TeddyStatus (*tensor_view)(void *device, Tensor *view);
  void (*tensor_free)(void *device, Tensor *m);
  void (*upload)(void *device, Tensor *m, const float *source);
  void (*download)(void *device, const Tensor *m, float *destination);
  float *(*map_read)(void *device, const Tensor *m);
  float *(*map_write)(void *device, Tensor *m);
  void (*clear)(void *device, Tensor *m);
  void (*fill)(void *device, Tensor *m, float value);
  void (*copy)(void *device, Tensor *dest, const Tensor *source);
  void (*add)(void *device, Tensor *output, const Tensor *a, const Tensor *b);
  void (*sub)(void *device, Tensor *output, const Tensor *a, const Tensor *b);
  void (*accumulate)(void *device, Tensor *dest, const Tensor *source);
  void (*scale)(void *device, Tensor *m, float scalar);
  void (*add_bias)(void *device, Tensor *output, const Tensor *value, const Tensor *bias);
  void (*add_bias_gradient)(void *device, Tensor *bias_gradient, const Tensor *upstream);

  void (*multiply)(void *device, Tensor *output, const Tensor *a, const Tensor *b, int transpose_a, int transpose_b, int zero_outputput);
  void (*batched_multiply)(void *device, Tensor *output, const Tensor *a, const Tensor *b, int transpose_a, int transpose_b, int zero_outputput);
  void (*reorder)(void *device, Tensor *outputput, const Tensor *input, const size_t *permutation, int accumulate);
  void (*relu)(void *device, Tensor *output, const Tensor *in);
  void (*relu_gradient)(void *device, Tensor *input_gradientient, const Tensor *input_value, const Tensor *upstream);
  void (*softmax)(void *device, Tensor *output, const Tensor *in);
  void (*softmax_gradient)(void *device, Tensor *input_gradient, const Tensor *softmax_output, const Tensor *upstream);
  void (*cross_entropy)(void *device, Tensor *output, const Tensor *predicted, const Tensor *expected);
  void (*cross_entropy_gradient_predicted)(void *device, Tensor *predicted_gradient, const Tensor *predicted_value, const Tensor *expected_value, const Tensor *upstream);
  void (*cross_entropy_gradient_expected)(void *device, Tensor *expected_gradient, const Tensor *predicted_value, const Tensor *upstream);
  void (*param_update)(void *device, Tensor *parameter, const Tensor *gradient, float scaled_learning_rate);
  void (*embedding)(void *device, Tensor *output, const Tensor *table, const Tensor *ids);
  void (*embedding_gradient)(void *device, Tensor *table_gradient, const Tensor *ids, const Tensor *upstream);
  void (*rms_norm)(void *device, Tensor *output, const Tensor *in);
  void (*relu_squared)(void *device, Tensor *output, const Tensor *in);
  void (*relu_squared_gradient)(void *device, Tensor *input_gradient, const Tensor *input_val, const Tensor *upstream);

  void (*accumulate_scaled)(void *device, Tensor *dest, const Tensor *source, float scale);
  void (*rope)(void *device, Tensor *output, const Tensor *in, const Tensor *table);
  void (*attention_softmax)(void *device, Tensor *output, const Tensor *in, float scale, int causal);
  void (*dropout)(void *device, Tensor *output, const Tensor *in, const DropoutMask *mask);
  void (*adamw_update)(void *device, Tensor *parameter, const Tensor *gradient, Tensor *first_moment, Tensor *second_moment, const AdamW *step);
  void (*frobenius_normalize)(void *device, Tensor *tensor, float epsilon);
  void (*sum_of_squares_store)(void *device, const Tensor *source, Tensor *destination, size_t index);
  void (*linear_combination)(void *device, Tensor *output, const Tensor *x, const Tensor *y, float alpha, float beta);
  void (*dropout_gradient)(void *device, Tensor *input_gradient, const Tensor *upstream, const DropoutMask *mask);
  void (*softmax_cross_entropy)(void *device, Tensor *loss, const Tensor *logits, const Tensor *targets, const Tensor *weights);
  void (*softmax_cross_entropy_gradient)(void *device, Tensor *logits_grad, const Tensor *logits, const Tensor *targets, const Tensor *weights, const Tensor *upstream);
  void (*attention_softmax_gradient)(void *device, Tensor *input_gradient, const Tensor *probabilities, const Tensor *upstream, float scale, int causal);
  void (*rope_gradient)(void *device, Tensor *input_gradient, const Tensor *upstream, const Tensor *table);
  void (*rms_norm_gradient)(void *device, Tensor *input_gradient, const Tensor *input_value, const Tensor *upstream);

  float (*sum)(void *device, const Tensor *m);
  size_t (*argmax)(void *device, const Tensor *m);
  float (*sum_of_squares)(void *device, const Tensor *m);

  void (*step_begin)(void *device);
  TeddyStatus (*step_end)(void *device);
  uint64_t (*accidental_barriers)(void *device);
  uint64_t (*batched_evictions)(void *device);
  void (*destroy)(void *device);
} ComputeOperations;

#define COMPUTE_OPERATIONS_LIST(ITEM) \
  ITEM(tensor_alloc) \
  ITEM(tensor_view) \
  ITEM(tensor_free) \
  ITEM(upload) \
  ITEM(download) \
  ITEM(map_read) \
  ITEM(map_write) \
  ITEM(clear) \
  ITEM(fill) \
  ITEM(copy) \
  ITEM(add) \
  ITEM(sub) \
  ITEM(accumulate) \
  ITEM(scale) \
  ITEM(add_bias) \
  ITEM(add_bias_gradient) \
  ITEM(multiply) \
  ITEM(batched_multiply) \
  ITEM(reorder) \
  ITEM(relu) \
  ITEM(relu_gradient) \
  ITEM(softmax) \
  ITEM(softmax_gradient) \
  ITEM(cross_entropy) \
  ITEM(cross_entropy_gradient_predicted) \
  ITEM(cross_entropy_gradient_expected) \
  ITEM(param_update) \
  ITEM(embedding) \
  ITEM(embedding_gradient) \
  ITEM(rms_norm) \
  ITEM(relu_squared) \
  ITEM(relu_squared_gradient) \
  ITEM(accumulate_scaled) \
  ITEM(rope) \
  ITEM(attention_softmax) \
  ITEM(dropout) \
  ITEM(adamw_update) \
  ITEM(linear_combination) \
  ITEM(frobenius_normalize) \
  ITEM(sum_of_squares_store) \
  ITEM(dropout_gradient) \
  ITEM(softmax_cross_entropy) \
  ITEM(softmax_cross_entropy_gradient) \
  ITEM(attention_softmax_gradient) \
  ITEM(rope_gradient) \
  ITEM(rms_norm_gradient) \
  ITEM(sum) \
  ITEM(argmax) \
  ITEM(sum_of_squares) \
  ITEM(step_begin) \
  ITEM(step_end) \
  ITEM(accidental_barriers) \
  ITEM(batched_evictions) \
  ITEM(destroy)

#define COMPUTE_OPERATIONS_LIST_ENTRY(ENTRY) +1
  _Static_assert(sizeof(ComputeOperations) == sizeof(const char *) + sizeof(void (*)(void)) * (0 COMPUTE_OPERATIONS_LIST(COMPUTE_OPERATIONS_LIST_ENTRY)), "every compute operations must appear in the OpList");
#undef COMPUTE_OPERATIONS_LIST_ENTRY

typedef struct {
  DeviceType device;
  void *device_handle;
  ComputeOperations operations;
} ComputeBackend;

typedef struct {
  const char *device_name;
  const char *metal_shader_path;
  const char *metal_math_mode;
  double metal_minimum_flop;
  bool blas;
  const char *device_request_source;
  bool refuse_cpu_fallback;
} ComputeBackendRequest;

const ComputeOperations *compute_operations_cpu(void);
#ifdef TEDDY_HAS_METAL
  void compute_operations_metal(CompuComputeOperations *optable_out);
#endif

TEDDY_PREFLIGHT_CHECK TeddyStatus start_backend(const ComputeBackendRequest *request, ComputeBackend *backend_out);

#endif
