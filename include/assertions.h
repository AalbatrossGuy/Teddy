#ifndef ASSERTIONS_H
#define ASSERTIONS_H

_Noreturn void teddy_assert_fail(const char *expression, const char *file, int line);

#if defined(TEDDY_DEBUG) || defined(TEDDY_ASSERTS)
#define TEDDY_ASSERT(condition) \
  ((condition) ? (void) 0 : teddy_assert_fail(#condition, __FILE__, __LINE__))
#else
#define TEDDY_ASSERT(condition) ((void) sizeof((condition) ? 1: 0))
#endif

#endif
