#ifndef ARITHMETIC_CHECK_H
#define ARITHMETIC_CHECK_H

#include "status.h"
#include <stddef.h>

#if defined(__clang__)
#define ALLOW_UNSIGNED_WRAP __attribute__((no_sanitize("unsigned-integer-overflow", "unsigned-shift-base")))
#else
#define ALLOW_UNALLOW_UNSIGNED_WRAP
#endif

TEDDY_PREFLIGHT_CHECK static inline TeddyStatus multiplication_size_check(size_t a, size_t b, size_t *product_c) {
  size_t product = 0;
  if (__builtin_mul_overflow(a, b, &product)) { return TEDDY_STATUS_OVERFLOW; }
  *product_c = product;
  return TEDDY_STATUS_OK;
}

TEDDY_PREFLIGHT_CHECK static inline TeddyStatus addition_size_check(size_t a, size_t b, size_t *sum_c) {
  size_t sum = 0;
  if (__builtin_add_overflow(a, b, &sum)) { return TEDDY_STATUS_OVERFLOW; }
  *sum_c = sum;
  return TEDDY_STATUS_OK;
}

#endif
