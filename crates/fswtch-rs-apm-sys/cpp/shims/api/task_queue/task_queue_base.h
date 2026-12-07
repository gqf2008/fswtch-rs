// fswtch-apm shim: api/task_queue/task_queue_base.h
//
// api/audio/audio_processing.h only mentions `TaskQueueBase*` in a couple of
// virtual-method signatures (AecDump attach). No vendored translation unit
// dereferences it, so a forward declaration is sufficient. Avoids pulling the
// real task-queue / absl-any_invocable / location fan-out.

#ifndef API_TASK_QUEUE_TASK_QUEUE_BASE_H_
#define API_TASK_QUEUE_TASK_QUEUE_BASE_H_

namespace webrtc {

class TaskQueueBase;

}  // namespace webrtc

#endif  // API_TASK_QUEUE_TASK_QUEUE_BASE_H_
