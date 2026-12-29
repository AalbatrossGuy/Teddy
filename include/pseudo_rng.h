#ifndef PSEUDO_RNG_H
#define PSEUDO_RNG_H

#include <stdint.h>

typedef struct {
  uint64_t state;
  uint64_t increment_by;
} PCG; // Permuted Congruential Generator

typedef enum {
  RANDOM_STREAM_WEIGHT_INIT = 1,
  RANDOM_STREAM_SHUFFLE = 2,
  RANDOM_STREAM_DEMO_SAMPLE = 3,
  RANDOM_STREAM_DROPOUT = 4,
  RANDOM_STREAM_SCORE_TIES = 5,
  RANDOM_STREAM_COUNT = 6
} RandomStreamID;

void pcg_seed(PCG *generator, uint64_t init_state, uint64_t stream_selector);
uint32_t pcg_next(PCG *generator);
uint32_t pcg_bounded(PCG *generator, uint32_t bound);
float pcg_float(PCG *generator);

#endif
