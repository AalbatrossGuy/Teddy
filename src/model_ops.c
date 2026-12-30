#include "model_ops.h"
#include "arithmetic_check.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

static size_t valid_id(float id, size_t vocabulary) {
  bool in_range = id >= 0.0f && id < (float)vocabulary;
  return in_range ? (size_t)id : vocabulary;
}

void compute_embedding_forward(float *output, const float *table, const float *ids, size_t id_count, size_t width, size_t vocabulary) {
  for (size_t position = 0; position < id_count; position++) {
    size_t row = valid_id(ids[position], vocabulary);
    float *target = output + position * width;
    if (row == vocabulary) {
      memset(target, 0, width * sizeof(float));
      continue;
    }
    memcpy(target, table + row * width, width * sizeof(float));
  }
}

void compute_embedding_backward(float *table_gradient, const float *ids, const float *upstream, size_t id_count, size_t width, size_t vocabulary) {
  for (size_t position = 0; position < id_count; position++) {
    size_t row = valid_id(ids[position], vocabulary);
    if (row == vocabulary) {
      continue;
    }
    float *target = table_gradient + row * width;
    const float *source = upstream + position * width;
    for (size_t column = 0; column < width; column++) {
      target[column] += source[column];
    }
  }
}

static float inverse_root_mean_square(const float *row, size_t width) {
  float sum = 0.0f;
  for (size_t column = 0; column < width; column++) {
    sum += row[column] * row[column];
  }
  return 1.0f / sqrtf(sum / (float)width + RMS_NORM_EPSILON);
}

void compute_rms_norm_forward(float *output, const float *input, size_t rows, size_t width) {
  for (size_t row = 0; row < rows; row++) {
    const float *row_in = input + row * width;
    float inverse = inverse_root_mean_square(row_in, width);
    for (size_t column = 0; column < width; column++) {
      output[row * width + column] = row_in[column] * inverse;
    }
  }
}

void compute_rms_norm_backward(float *input_gradient, const float *input, const float *upstream, size_t rows, size_t width) {
  for (size_t row = 0; row < rows; row++) {
    const float *row_in = input + row * width;
    const float *row_upstream = upstream + row * width;
    float inverse = inverse_root_mean_square(row_in, width);
    float dot = 0.0f;
    for (size_t column = 0; column < width; column++) {
      dot += row_upstream[column] * row_in[column] * inverse;
    }
    float mean_dot = dot / (float)width;
    for (size_t column = 0; column < width; column++) {
      float normalised = row_in[column] * inverse;
      input_gradient[row * width + column] +=
          (row_upstream[column] - normalised * mean_dot) * inverse;
    }
  }
}

void compute_relu_squared_forward(float *output, const float *input, size_t count) {
  for (size_t index = 0; index < count; index++) {
    float positive = input[index] > 0.0f ? input[index] : 0.0f;
    output[index] = positive * positive;
  }
}

void compute_relu_squared_backward(float *input_gradient, const float *input, const float *upstream, size_t count) {
  for (size_t index = 0; index < count; index++) {
    float positive = input[index] > 0.0f ? input[index] : 0.0f;
    input_gradient[index] += 2.0f * positive * upstream[index];
  }
}

void compute_accumulate_scaled(float *destination, const float *source, float scale, size_t count) {
  for (size_t index = 0; index < count; index++) {
    destination[index] += scale * source[index];
  }
}

void compute_rope_table(float *table, size_t positions, size_t width, double base) {
  size_t pairs = width / 2;
  for (size_t position = 0; position < positions; position++) {
    for (size_t pair = 0; pair < pairs; pair++) {
      double frequency = 1.0 / pow(base, (double)(2 * pair) / (double)width);
      double angle = (double)position * frequency;
      table[(position * pairs + pair) * 2] = (float)cos(angle);
      table[(position * pairs + pair) * 2 + 1] = (float)sin(angle);
    }
  }
}

static void rotate_row(float *output, const float *input, const float *angles, size_t pairs, float direction, bool accumulate) {
  for (size_t pair = 0; pair < pairs; pair++) {
    float cosine = angles[2 * pair];
    float sine = direction * angles[2 * pair + 1];
    float first = input[pair];
    float second = input[pair + pairs];
    float rotated_first = first * cosine + second * sine;
    float rotated_second = second * cosine - first * sine;
    output[pair] = accumulate ? output[pair] + rotated_first : rotated_first;
    output[pair + pairs] = accumulate ? output[pair + pairs] + rotated_second : rotated_second;
  }
}

void compute_rope_forward(float *output, const float *input, const float *table, const RoPELayout *layout) {
  size_t pairs = layout->width / 2;
  for (size_t row = 0; row < layout->rows; row++) {
    const float *angles = table + (row % layout->positions) * pairs * 2;
    rotate_row(output + row * layout->width, input + row * layout->width, angles, pairs, 1.0f, false);
  }
}

void compute_rope_backward(float *input_gradient, const float *upstream, const float *table, const RoPELayout *layout) {
  size_t pairs = layout->width / 2;
  for (size_t row = 0; row < layout->rows; row++) {
    const float *angles = table + (row % layout->positions) * pairs * 2;
    rotate_row(input_gradient + row * layout->width, upstream + row * layout->width, angles, pairs,
               -1.0f, true);
  }
}

static size_t allowed_columns(size_t row, size_t columns, bool causal) {
  return causal ? row % columns + 1 : columns;
}

void compute_attention_softmax_forward(float *output, const float *input, size_t rows, size_t columns, float scale, bool causal) {
  for (size_t row = 0; row < rows; row++) {
    const float *row_in = input + row * columns;
    float *row_out = output + row * columns;
    size_t allowed = allowed_columns(row, columns, causal);
    for (size_t column = 0; column < allowed; column++) {
      row_out[column] = scale * row_in[column];
    }
    float maximum = row_out[0];
    for (size_t column = 1; column < allowed; column++) {
      maximum = row_out[column] > maximum ? row_out[column] : maximum;
    }
    float sum = 0.0f;
    for (size_t column = 0; column < allowed; column++) {
      row_out[column] = expf(row_out[column] - maximum);
      sum += row_out[column];
    }
    for (size_t column = 0; column < columns; column++) {
      row_out[column] = column < allowed ? row_out[column] / sum : 0.0f;
    }
  }
}

void compute_attention_softmax_backward(float *input_gradient, const float *probabilities, const float *upstream, size_t rows, size_t columns, float scale, bool causal) {
  bool in_place = input_gradient == upstream;
  for (size_t row = 0; row < rows; row++) {
    const float *row_p = probabilities + row * columns;
    const float *row_upstream = upstream + row * columns;
    size_t allowed = allowed_columns(row, columns, causal);
    float dot = 0.0f;
    for (size_t column = 0; column < allowed; column++) {
      dot += row_p[column] * row_upstream[column];
    }
    float *row_gradient = input_gradient + row * columns;
    for (size_t column = 0; column < allowed; column++) {
      float softmax_gradient = row_p[column] * (row_upstream[column] - dot);
      float before = in_place ? 0.0f : row_gradient[column];
      row_gradient[column] = fmaf(scale, softmax_gradient, before);
    }
    for (size_t column = allowed; in_place && column < columns; column++) {
      row_gradient[column] = 0.0f;
    }
  }
}

static float row_log_sum_exp(const float *row, size_t columns) {
  float maximum = row[0];
  for (size_t column = 1; column < columns; column++) {
    maximum = row[column] > maximum ? row[column] : maximum;
  }
  float sum = 0.0f;
  for (size_t column = 0; column < columns; column++) {
    sum += expf(row[column] - maximum);
  }
  return maximum + logf(sum);
}

void compute_softmax_cross_entropy_forward(float *loss, const float *logits, const float *targets, const float *weights, size_t rows, size_t columns) {
  for (size_t row = 0; row < rows; row++) {
    size_t target = valid_id(targets[row], columns);
    const float *row_logits = logits + row * columns;
    bool counted = target < columns && weights[row] != 0.0f;
    loss[row] =
        counted ? weights[row] * (row_log_sum_exp(row_logits, columns) - row_logits[target]) : 0.0f;
  }
}

void compute_softmax_cross_entropy_backward(float *logits_gradient, const float *logits, const float *targets, const float *weights, const float *upstream, size_t rows, size_t columns) {
  for (size_t row = 0; row < rows; row++) {
    size_t target = valid_id(targets[row], columns);
    float factor = weights[row] * upstream[row];
    if (target == columns || factor == 0.0f) {
      continue;
    }
    const float *row_logits = logits + row * columns;
    float log_sum = row_log_sum_exp(row_logits, columns);
    float *row_gradient = logits_gradient + row * columns;
    for (size_t column = 0; column < columns; column++) {
      float probability = expf(row_logits[column] - log_sum);
      row_gradient[column] += factor * (probability - (column == target ? 1.0f : 0.0f));
    }
  }
}

/* Bit scrambler code was referenced from these two sites (cause no way I make one by myself ;-;-;):
* https://zimbry.blogspot.com/2011/09/better-bit-mixing-improving-on.html
* https://prng.di.unimi.it/splitmix.c
*/

ALLOW_UNSIGNED_WRAP static uint64_t mix_bits(uint64_t value) {
  value ^= value >> 30;
  value *= 0xBF58476D1CE4E5B9u;
  value ^= value >> 27;
  value *= 0x94D049BB133111EBu;
  return value ^ (value >> 31);
}

ALLOW_UNSIGNED_WRAP uint32_t compute_dropout_draw(uint64_t seed, uint64_t step, uint64_t node, uint64_t element) {
  uint64_t state = mix_bits(seed + 0x9E3779B97F4A7C15u * (step + 1u));
  state = mix_bits(state ^ (0xD6E8FEB86659FD93u * (node + 1u)));
  state = mix_bits(state ^ element);
  return (uint32_t)(state >> (64u - DROPOUT_HASH_BITS));
}

ALLOW_UNSIGNED_WRAP uint64_t compute_dropout_pass_seed(uint64_t seed, uint32_t pass) {
  if (pass == 0) {
    return seed;
  }
  return mix_bits(seed ^ (0xA0761D6478BD642Fu * (uint64_t)pass));
}

uint32_t compute_dropout_threshold(float rate) {
  double scaled = (double)rate * (double)(1u << DROPOUT_HASH_BITS);
  return scaled <= 0.0 ? 0u : (uint32_t)scaled;
}

void compute_dropout_forward(float *output, const float *input, size_t count, uint64_t seed, uint64_t step, uint64_t node, uint32_t drop_threshold, float keep_scale, bool accumulate) {
  for (size_t index = 0; index < count; index++) {
    bool kept = compute_dropout_draw(seed, step, node, index) >= drop_threshold;
    float value = kept ? input[index] * keep_scale : 0.0f;
    output[index] = accumulate ? output[index] + value : value;
  }
}

void compute_adamw_update(float *parameter, const float *gradient, float *first_moment, float *second_moment, size_t count, float step_size, float decay, float beta1, float beta2, float epsilon) {
  for (size_t index = 0; index < count; index++) {
    float g = gradient[index];
    first_moment[index] = beta1 * first_moment[index] + (1.0f - beta1) * g;
    second_moment[index] = beta2 * second_moment[index] + (1.0f - beta2) * g * g;
    float decayed = parameter[index] - decay * parameter[index];
    parameter[index] =
        decayed - step_size * first_moment[index] / (sqrtf(second_moment[index]) + epsilon);
  }
}

void compute_linear_combination(float *output, const float *x, const float *y, float alpha, float beta, size_t count) {
  for (size_t index = 0; index < count; index++) {
    output[index] = alpha * x[index] + beta * y[index];
  }
}

