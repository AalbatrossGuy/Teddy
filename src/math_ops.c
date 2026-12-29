#include "math_ops.h"
#include "assertions.h"

/* SGEMM docs: https://netlib.org/blas/sgemm.f */

#ifdef TEDDY_HAS_APPLE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif
#include <limits.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

void compute_math_addition(float *output, const float *term_a, const float *term_b, size_t total) {
  for (size_t i = 0; i < total; i++) {
    output[i] = term_a[i] + term_b[i];
  }
}

void compute_math_subtraction(float *output, const float *term_a, const float *term_b, size_t total) {
  for (size_t i = 0; i < total; i++) {
    output[i] = term_a[i] - term_b[i];
  }
}

void compute_math_scale(float *data, float scalar_term, size_t total) {
  for (size_t i = 0; i < total; i++) {
    data[i] *= scalar_term;
  }
}

void compute_math_fill(float *data, float value, size_t total) {
  for (size_t i = 0; i < total; i++) {
    data[i] = value;
  }
}

void compute_math_clear(float *data, size_t total) {
  memset(data, 0, sizeof(float) * total);
}

void compute_math_copy(float *destination, const float *src, size_t total) {
  memcpy(destination, src, sizeof(float) * total);
}

void compute_math_accumulate(float *destination, const float *src, size_t total) {
  for (size_t i = 0; i < total; i++) {
    destination[i] += src[i];
  }
}

void compute_add_bias(float *output, const float *value, const float *bias, size_t rows, size_t columns) {
  for (size_t row = 0; row < rows; row++) {
    for (size_t column = 0; column < columns; column++) {
      output[row * columns + column] = value[row * columns + column] + bias[column];
    }
  }
}

void compute_add_bias_gradient(float *bias_gradient, const float *upstream_gradient, size_t rows, size_t columns) {
  for (size_t column = 0; column < columns; column++) {
    float sum = 0.0f;
    for (size_t row = 0; row < rows; row++) {
      sum += upstream_gradient[row * columns + column];
    }
    bias_gradient[column] += sum;
  }
}

void compute_math_matrix_multiplication_nn(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output) {
  if (zero_output) {
    memset(output, 0, sizeof(float) * m * n);
  }

  for (size_t row = 0; row < m; row++) {
    for (size_t inner_row = 0; inner_row < k; inner_row++) {
      for (size_t column = 0; column < n; column++) {
        output[row * n + column] += term_a[row * k + inner_row] * term_b[inner_row * n + column];
      }
    }
  }
}

void compute_math_matrix_multiplication_nt(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output) {
  if (zero_output) {
    memset(output, 0, sizeof(float) * m * n);
  }

  for (size_t row = 0; row < m; row++) {
    for (size_t inner_row = 0; inner_row < k; inner_row++) {
      for (size_t column = 0; column < n; column++) {
        output[row * n + column] += term_a[row * k + inner_row] * term_b[column * k + inner_row];
      }
    }
  }
}

void compute_math_matrix_multiplication_tn(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output) {
  if (zero_output) {
    memset(output, 0, sizeof(float) * m * n);
  }

  for (size_t inner_row = 0; inner_row < k; inner_row++) {
    for (size_t row = 0; row < m; row++) {
      for (size_t column = 0; column < n; column++) {
        output[row * n + column] += term_a[inner_row * m + row] * term_b[inner_row * n + column];
      }
    }
  }
}

void compute_math_matrix_multiplication_tt(float *output, const float *term_a, const float *term_b, size_t m, size_t n, size_t k, int zero_output) {
  if (zero_output) {
    memset(output, 0, sizeof(float) * m * n);
  }

  for (size_t row = 0; row < m; row++) {
    for (size_t column = 0; column < n; column++) {
      for (size_t inner_row = 0; inner_row < k; inner_row++) {
        output[row * n + column] += term_a[inner_row * m + row] * term_b[column * k + inner_row];
      }
    }
  }
}

void compute_relu_forward(float *output, const float *input, size_t total) {
  for (size_t i = 0; i < total; i++) {
    output[i] = input[i] > 0.0f ? input[i] : 0.0f;
  }
}

void compute_relu_backward(float *input_gradient, const float *input, const float *upstream_gradient, size_t total) {
  for (size_t i = 0; i < total; i++) {
    input_gradient[i] += (input[i] > 0.0f) ? upstream_gradient[i] : 0.0f;
  }
}

void compute_softmax_forward(float *output, const float *input, size_t rows, size_t columns) {
  for (size_t row = 0; row < rows; row++) {
    const float *row_input = input + row * columns;
    float *row_output = output + row * columns;
    float max_value = row_input[0];
    for (size_t column = 1; column < columns; column++) {
      if (row_input[column] > max_value) {
        max_value = row_input[column];
      }
    }

    float exponential_sum = 0.0f;
    for (size_t column = 0; column < columns; column++) {
      float e = expf(row_input[column] - max_value);
      row_output[column] = e;
      exponential_sum += e;
    }

    float inverse_sum = 1.0f / exponential_sum;
    for (size_t column = 0; column < columns; column++) {
      row_output[column] *= inverse_sum;
    }
  }
}

void compute_softmax_backward(float *input_gradient, const float *softmax_output, const float *upstream_gradient, size_t rows, size_t columns) {
  for (size_t row = 0; row < rows; row++) {
    const float *row_softmax = softmax_output + row * columns;
    const float *row_upstream = upstream_gradient + row * columns;
    for (size_t i = 0; i < columns; i++) {
      float partial_sum = 0.0f;
      float si = row_softmax[i];

      for (size_t j = 0; j < columns; j++) {
        float sj = row_softmax[j];
        float jacobian_elem = (i == j) ? si * (1.0f - si) : -si * sj;
        partial_sum += jacobian_elem * row_upstream[j];
      }

      input_gradient[row * columns + i] += partial_sum;
    }
  }
}

void compute_cross_entropy_forward(float *output, const float *predicted, const float *expected, size_t total) {
  for (size_t i = 0; i < total; i++) {
    if (expected[i] == 0.0f) {
      output[i] = 0.0f;
    } else {
      float clamped_data = predicted[i] > 1e-7f ? predicted[i] : 1e-7f;
      output[i] = -expected[i] * logf(clamped_data);
    }
  }
}

void compute_cross_entropy_predicted(float *predicted_gradient, const float *predicted_value, const float *expected_value, const float *upstream_gradient, size_t total) {
  for (size_t i = 0; i < total; i++) {
    float clamped_data = predicted_value[i] > 1e-7f ? predicted_value[i] : 1e-7f;
    predicted_gradient[i] += (-expected_value[i] / clamped_data) * upstream_gradient[i];
  }
}

void compute_cross_entropy_expected(float *expected_gradient, const float *predicted_value, const float *upstream_gradient, size_t total) {
  for (size_t i = 0; i < total; i++) {
    float clamped_data = predicted_value[i] > 1e-7f ? predicted_value[i] : 1e-7f;
    expected_gradient[i] += (-logf(clamped_data)) * upstream_gradient[i];
  }
}

void compute_param_update(float *parameter, const float *gradient, float scaled_learning_rate, size_t total) {
  for (size_t i = 0; i < total; i++) {
    parameter[i] -= scaled_learning_rate * gradient[i];
  }
}

float compute_sum_of_squares(const float *data, size_t total) {
  double accumulator = 0.0;
  for (size_t i = 0; i < total; i++) {
    accumulator += (double)data[i] * (double)data[i];
  }
  return (float)accumulator;
}

// Apple's Accelerate Framework (BLAS)

bool compute_math_has_blas(void) {
#ifdef TEDDY_HAS_APPLE_ACCELERATE
  return true;
#else
  return false;
#endif
}

#ifdef TEDDY_HAS_APPLE_ACCELERATE
static __LAPACK_int blas_dimension(size_t value) {
  TEDDY_ASSERT(value <= (size_t)INT_MAX);
  return (__LAPACK_int)value;
}
#endif

void compute_math_matrix_multiplication_blas(float *output, const float *term_a, const float *term_b, const MatrixMultiplicationLayout *layout) {
#ifdef TEDDY_HAS_APPLE_ACCELERATE
  cblas_sgemm(CblasRowMajor, layout->transpose_a ? CblasTrans : CblasNoTrans, layout->transpose_b ? CblasTrans : CblasNoTrans, blas_dimension(layout->m),
              blas_dimension(layout->n), blas_dimension(layout->k), 1.0f, term_a, blas_dimension(layout->a_columns), term_b, blas_dimension(layout->b_columns),
              layout->zero_output ? 0.0f : 1.0f, output, blas_dimension(layout->n));
#else
  (void)output;
  (void)term_a;
  (void)term_b;
  (void)layout;
  TEDDY_ASSERT(compute_math_has_blas());
#endif
}

bool compute_reorder_layout(const size_t *input_shape, size_t rank, const size_t *permutation, ReorderLayout *layout_output) {
  if (rank == 0 || rank > 4) {
    return false;
  }
  size_t input_strides[4] = {0, 0, 0, 0};
  size_t stride = 1;
  for (size_t remaining = rank; remaining > 0; remaining--) {
    input_strides[remaining - 1] = stride;
    stride *= input_shape[remaining - 1];
  }
  bool seen[4] = {false, false, false, false};
  layout_output->rank = rank;
  for (size_t dimension = 0; dimension < rank; dimension++) {
    size_t source = permutation[dimension];
    if (source >= rank || seen[source]) {
      return false;
    }
    seen[source] = true;
    layout_output->output_shape[dimension] = input_shape[source];
    layout_output->input_strides[dimension] = input_strides[source];
  }
  return true;
}

void compute_reorder(float *output, const float *input, const ReorderLayout *layout, size_t total, bool accumulate) {
  for (size_t index = 0; index < total; index++) {
    size_t remaining = index;
    size_t offset = 0;
    for (size_t dimension = layout->rank; dimension > 0; dimension--) {
      size_t extent = layout->output_shape[dimension - 1];
      offset += (remaining % extent) * layout->input_strides[dimension - 1];
      remaining /= extent;
    }
    output[index] = accumulate ? output[index] + input[offset] : input[offset];
  }
}

