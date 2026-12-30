#ifndef MODEL_OPS_H
#define MODEL_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DROPOUT_HASH_BITS 24u

#define RMS_NORM_EPSILON 1.1920929e-07f
#define ROPE_DEFAULT_BASE 100000.0

typedef struct {
  size_t rows;
  size_t positions;
  size_t width;
} RoPELayout; // Shape information for RoPE: Rotary Position Embedding

void compute_embedding_forward(float *output, const float *table, const float *ids, size_t id_count, size_t width, size_t vocabulary);
void compute_embedding_backward(float *table_gradient, const float *ids, const float *upstream, size_t id_count, size_t width, size_t vocabulary);
void compute_rms_normalisation_forward(float *output, const float *input, size_t rows, size_t width);
void compute_rms_normalisation_backward(float *input_gradient, const float *input, const float *upstream, size_t rows, size_t width);
void compute_relu_squared_forward(float *output, const float *input, size_t count);
void compute_relu_squared_backward(float *input_gradient, const float *input, const float *upstream, size_t count);
void compute_accumulate_scaled(float *destination, const float *source, float scale, size_t count);
void compute_rope_table(float *table, size_t positions, size_t width, double base);
void compute_rope_forward(float *output, const float *input, const float *table, const RoPELayout *layout);
void compute_rope_backward(float *input_gradient, const float *upstream, const float *table, const RoPELayout *layout);
void compute_attention_softmax_forward(float *output, const float *input, size_t rows, size_t columns, float scale, bool causal); // don't read it as casual (yeah ik that mistake happens lol)
void compute_attention_softmax_backward(float *input_gradient, const float *probabilities, const float *upstream, size_t rows, size_t columns, float scale, bool causal);
void compute_softmax_cross_entropy_forward(float *loss, const float *logits, const float *targets, const float *weights, size_t rows, size_t columns);
void compute_softmax_cross_entropy_backward(float *logits_gradient, const float *logits, const float *targets, const float *weights, const float *upstream, size_t rows, size_t columns);
uint32_t compute_dropout_draw(uint64_t seed, uint64_t step, uint64_t node, uint64_t element);
uint64_t compute_dropout_pass_seed(uint64_t seed, uint32_t pass);
uint32_t compute_dropout_threshold(float rate);
void compute_dropout_forward(float *output, const float *input, size_t count, uint64_t seed, uint64_t step, uint64_t node, uint32_t drop_threshold, float keep_scale, bool accumulate);
void compute_adamw_update(float *parameter, const float *gradient, float *first_moment, float *second_moment, size_t count, float step_size, float decay, float beta1, float beta2, float epsilon);
void compute_linear_combination(float *output, const float *x, const float *y, float alpha, float beta, size_t count);

#endif

