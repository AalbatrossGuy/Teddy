#ifndef STATUS_H
#define STATUS_H

#define TEDDY_PREFLIGHT_CHECK __attribute__((warn_unused_result))

#define TEDDY_STATUS_LIST(ITEM) \
  ITEM(TEDDY_STATUS_OK, "OK") \
  ITEM(TEDDY_STATUS_OOM, "Out of Memory") \
  ITEM(TEDDY_STATUS_OVERFLOW, "Size Arithmetic Overflow") \
  ITEM(TEDDY_STATUS_INVALID_ARGUMENT, "Invalid Argument") \
  ITEM(TEDDY_STATUS_INVALID_SETTING, "Invalid Setting") \
  ITEM(TEDDY_STATUS_IO_ERROR, "File I/O Error. Is file valid?") \
  ITEM(TEDDY_STATUS_BAD_FORMAT, "File contents badly formed") \
  ITEM(TEDDY_STATUS_SHAPE_MISMATCH, "Tensor shapes don't match") \
  ITEM(TEDDY_STATUS_BACKEND_NOT_FOUND, "Compute backend not found") \
  ITEM(TEDDY_STATUS_DEVICE_ERROR, "GPU failed") \
  ITEM(TEDDY_STATUS_OVER_BUDGET, "Tensor memory exceeds upper bound") \
  ITEM(TEDDY_STATUS_NOT_FINITE, "Loss/Gradient Norm not finite") \
  ITEM(TEDDY_STATUS_INTERRUPTED, "Stopped after saving checkpoint") \
  ITEM(TEDDY_STATUS_GUARD_STOPPED, "Stopped forcefully by run guard after checkpoint save")

typedef enum {
  #define TEDDY_STATUS_ENUM(status_code, status_message) status_code, 
    TEDDY_STATUS_LIST(TEDDY_STATUS_ENUM)
  #undef TEDDY_STATUS_ENUM
    TEDDY_STATUS_COUNT
} TeddyStatus;

const char *teddy_status_message(TeddyStatus status);

#endif
