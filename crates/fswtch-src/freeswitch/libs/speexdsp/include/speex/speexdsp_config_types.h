/* speexdsp_config_types.h — hand-written fixed-width shim for the vendored,
 * headers-only speexdsp bundled with fswtch-src.
 *
 * Upstream speexdsp generates this file from `speexdsp_config_types.h.in` via
 * autoconf. On non-Windows platforms `speexdsp_types.h` does
 * `#include "speexdsp_config_types.h"` to obtain the spx_* fixed-width types
 * (on Windows it uses __int16/__int32 directly and never reaches this file).
 * The vendored build bypasses autoconf, so we provide the standard C99
 * <stdint.h> definitions directly — identical to what configure would emit on
 * any normal Unix target. */
#ifndef SPEEXDSP_CONFIG_TYPES_H
#define SPEEXDSP_CONFIG_TYPES_H

#include <stdint.h>

typedef int16_t spx_int16_t;
typedef uint16_t spx_uint16_t;
typedef int32_t spx_int32_t;
typedef uint32_t spx_uint32_t;

#endif /* SPEEXDSP_CONFIG_TYPES_H */
