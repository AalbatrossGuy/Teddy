#ifndef MATH_OPS_H
#define MATH_OPS_H

#include <stdbool.h>
#include <stddef.h>

typedef struct {
  bool transpose_a;
  bool transpose_b;
  bool zero_output;
  size_t m;
  size_t n;
  size_t k;
  size_t a_columns;
  size_t b_columns;
} MatrixMultiplicationLayout;

typedef struct {
  size_t rank;
  size_t output_shape[4];
  size_t input_strides[4];
} ReorderLayout;

void compute_math_addition(float *output, const float *term_a, const float *term_b, size_t total);
void compute_math_subtraction(float *output, const float *term_a, const float *term_b, size_t total);
void compute_math_scale(float *data, float scalar_term, size_t total);
void compute_math_fill(float *data, float value, size_t total);
void compute_math_clear(float *data, size_t total);
void compute_math_copy(float *destination, const float *src, size_t total);
void compute_math_accumulate(float *destination, const float *src, size_t total);
void compute_add_bias(float *output, const float *value, const float *bias, size_t rows, size_t columns);
void compute_add_bias_gradient(float *bias_gradient, const float *upstream_gradient, size_t rows, size_t columns);
void compute_math_matrix_multiplication_nn(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output);
void compute_math_matrix_multiplication_nt(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output);
void compute_math_matrix_multiplication_tn(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output);
void compute_math_matrix_multiplication_tt(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output);

bool compute_reorder_layout(const size_t *input_shape, size_t rank, const size_t *permutation, ReorderLayout *layout_output);
void compute_reorder(float *output, const float *input, const ReorderLayout *layout, size_t total, bool accumulate);
bool compute_math_has_blas(void);

void compute_math_matrix_multiplication_blas(float *output, const float *term_a, const float *term_b, const MatrixMultiplicationLayout *layout);
void compute_relu_forward(float *output, const float *input, size_t total);
void compute_relu_backward(float *input_gradient, const float *input, const float *upstream_gradient, size_t total);
void compute_softmax_forward(float *output, const float *input, size_t rows, size_t columns);
void compute_softmax_backward(float *input_gradient, const float *softmax_output, const float *upstream_gradient, size_t rows, size_t columns);
void compute_cross_entropy_forward(float *output, const float *predicted, const float *expected, size_t total);
void compute_cross_entropy_predicted(float *predicted_gradient, const float *predicted_value, const float *expected_value, const float *upstream_gradient, size_t total);
void compute_cross_entropy_expected(float *expected_gradient, const float *predicted_value, const float *upstream_gradient, size_t total);
void compute_param_update(float *parameter, const float *gradient, float scaled_learning_rate, size_t total);
float compute_sum_of_squares(const float *data, size_t total);

#endif

