/* References used for writing this Permuted Congruential Generator (PCG):
* https://github.com/imneme/pcg-c-basic/blob/master/pcg_basic.c
* https://www.pcg-random.org/using-pcg-c-basic.html
*
* and yes, I actually learnt PCG JUST for Teddy AHAHAHAHAHHAH
*/

#include "pseudo_rng.h"
#include "assertions.h"
#include "arithmetic_check.h"
#include <stdint.h>

#define PCG_MULTIPLIER 6364136223846793005u

ALLOW_UNSIGNED_WRAP
uint32_t pcg_next(PCG *generator) {
  uint64_t previous_state = generator->state;
  generator->state = previous_state * PCG_MULTIPLIER + generator->increment_by;
  uint32_t xor_shifted = (uint32_t)(((previous_state >> 18u) ^ previous_state) >> 27u);
  uint32_t rotation = (uint32_t)(previous_state >> 59u);
  return (xor_shifted >> rotation) | (xor_shifted << ((0u - rotation) & 31u));
}

ALLOW_UNSIGNED_WRAP
void pcg_seed(PCG *generator, uint64_t init_state, uint64_t stream_selector) {
generator->state = 0u;
generator->increment_by = (stream_selector << 1u) | 1u;
pcg_next(generator);
generator->state += init_state;
pcg_next(generator);
}

ALLOW_UNSIGNED_WRAP
uint32_t pcg_bounded(PCG *generator, uint32_t bound) {
  TEDDY_ASSERT(bound > 0);
  uint32_t boundary_threshold = (0u - bound) % bound;
  for (;;) {
    uint32_t value = pcg_next(generator);
    if (value >= boundary_threshold) {
      return value % bound;
    }
  }
}

float pcg_float(PCG *generator) {
  return (float) (pcg_next(generator) >> 8) * (1.0f / 16777216.0f);
}
