#include "status.h"
#include "assert.h"
#include "assertions.h"

#include <stdio.h>
#include <stdlib.h>

static const char *const teddy_status_messages[TEDDY_STATUS_COUNT] = {
  #define TEDDY_STATUS_MESSAGE_ENTRY(status_code, status_message) status_message, TEDDY_STATUS_LIST(TEDDY_STATUS_MESSAGE_ENTRY)
  #undef TEDDY_STATUS_MESSAGE_ENTRY
};

const char *teddy_status_message(TeddyStatus status) {
  if ((unsigned) status >= (unsigned) TEDDY_STATUS_COUNT) {
    return "Teddy: Unknown status";
  }
  return teddy_status_messages[status];
}

void teddy_assert_fail(const char *expression, const char *file, int line) {
  fprintf(stderr, "Teddy: internal assertion failed: %s (%s:%d)\n", expression, file, line);
  abort();
}
