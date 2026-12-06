#pragma once

#include <stddef.h>
#include <stdint.h>

struct camera_source;

enum camera_stop
{
  CAMERA_COMPLETE,
  CAMERA_POOL_EXHAUSTED,
  CAMERA_PRODUCER_LATE,
};

struct camera_stats
{
  enum camera_stop stop;
  size_t produced, peak_used;
  int64_t start_ns, max_lateness_ns;
};

struct camera_frame
{
  const unsigned char* data;
  int64_t due_ns, ready_ns;
};

struct camera_source*
camera_start(const void* pattern,
             size_t pattern_frames,
             size_t frame_bytes,
             size_t buffers,
             size_t frames,
             size_t fps);

// A single consumer releases each frame before taking the next one.
int
camera_next(struct camera_source* camera, struct camera_frame* frame);

int64_t
camera_release(struct camera_source* camera);

int
camera_join(struct camera_source* camera, struct camera_stats* stats);

void
camera_destroy(struct camera_source* camera);
