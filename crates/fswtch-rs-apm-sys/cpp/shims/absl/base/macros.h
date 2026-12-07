// fswtch-apm shim: absl/base/macros.h
//
// The real Abseil macros header is large and pulls in compiler/attribute
// machinery. The only macro the vendored closure references is
// ABSL_DEPRECATE_AND_INLINE, used by api/array_view.h to annotate the
// ArrayView alias and MakeArrayView. Both are currently unused by the AEC3 /
// resampler closure, so the attribute expands to nothing rather than forcing a
// deprecation warning on every includer.

#ifndef ABSL_BASE_MACROS_H_
#define ABSL_BASE_MACROS_H_

#define ABSL_DEPRECATE_AND_INLINE()

#endif  // ABSL_BASE_MACROS_H_
