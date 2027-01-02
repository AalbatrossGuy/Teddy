#include "compute_backend.h"
#include "math_ops.h"
#include "status.h"

#ifdef TEDDY_HAS_METAL
#include "metal_ops.h"
#endif

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static void print_device_specs(const ComputeBackend *device, const ComputeBackendRequest *device_request) {
  printf("Teddy: Device Used: %s ", device->operations.name);

  #ifdef TEDDY_HAS_METAL
    if (device->device_type == METAL) {
      TeddyMetalDevice *metal_device = (TeddyMetalDevice *) device->device_handle;
      printf("| device: %s | working set size: %.1f GB", teddy_metal_device_name(metal_device), (double) teddy_metal_working_set_size(metal_device) / BYTES_PER_GB);
      printf("\nTeddy: gemm: MPS (switches to CPU below %.0f MFLOP) | math: %s", device_request ->metal_minimum_flop / 1.0e6, device_request->metal_math_mode);
  }
  #else
    (void) device_request;
  #endif

  printf("\nTeddy: CPU matrix multiplication? : %s\n", device_request->blas && compute_math_has_blas() ? "accelerate": "scalar");
}

static const char *device_request_source(const ComputeBackendRequest *request) {
  return request->device_request_source ? request->device_request_source : "TEDDY_BACKEND=metal";
}

static void init_cpu(ComputeBackend *backend_output) {
  backend_output->device_type = CPU;
  backend_output->device_handle = NULL;
  backend_output->operations = *compute_operations_cpu();
}

TeddyStatus start_backend(const ComputeBackendRequest *request, ComputeBackend *backend_output) {
  bool choice_metal = strcmp(request->device_name, "metal") == 0;
  bool choice_auto = strcmp(request->device_name, "auto") == 0;

  #ifdef TEDDY_HAS_METAL
    if (choice_metal || choice_auto) {
      TeddyMetalDevice *metal = teddy_metal_create(request->metal_shader_path, request->metal_math_mode);

      if (metal) {
        backend_output->device_type = METAL;
        backend_output->device_handle = metal;
        compute_operations_metal(&backend_output->operations);
        print_device_specs(backend_output, request);
        return TEDDY_STATUS_OK;
      }

      if (choice_metal) {
        fprintf(stderr, "Teddy: %s but no usable Metal device found\n", device_request_source(request));
        return TEDDY_STATUS_BACKEND_NOT_FOUND;
      }

      if (request->refuse_cpu_fallback) {
        fprintf(stderr, "Teddy: Metal not found, CPU fallback refused. Set TEDDY_BACKEND=cpu to force the run on CPU.\n");
        return TEDDY_STATUS_BACKEND_NOT_FOUND;
      }

      printf("Teddy: Metal not found, falling back to CPU.\n");
    }

  #else
    if (choice_metal) {
      fprintf(stderr, "Teddy: %s, this build has no Metal backend.\n", device_request_source(request));
      return TEDDY_STATUS_BACKEND_NOT_FOUND;
    }

    if (choice_auto && request->refuse_cpu_fallback) {
      fprintf(stderr, "Teddy: Metal not found, CPU fallback refused. Set TEDDY_BACKEND=cpu to force the run on CPU.\n");
      return TEDDY_STATUS_BACKEND_NOT_FOUND;
    }
  #endif

  init_cpu(backend_output);
  print_device_specs(backend_output, request);
  return TEDDY_STATUS_OK;
}

void stop_backend(ComputeBackend *backend) {
  if (!backend || !backend->device_handle) {
    return;
  }

  backend->operations.destroy(backend->device_handle);
  backend->device_handle = NULL;
}
