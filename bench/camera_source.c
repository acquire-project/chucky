#include "camera_source.h"

#include "platform/platform.h"

#include <stdlib.h>
#include <string.h>

struct camera_slot
{
  int64_t ready_ns, returned_ns;
};

struct camera_source
{
  struct platform_thread* thread;
  struct platform_mutex* mutex;
  struct platform_cond* changed;
  const unsigned char* pattern;
  unsigned char* pool;
  struct camera_slot* slots;
  size_t pattern_frames, frame_bytes, buffers, frames, fps;
  struct camera_stats stats;
  size_t released;
  int finished, cancel;
};

static int64_t
offset_ns(size_t frames, size_t fps)
{
  return (int64_t)frames * 1000000000 / (int64_t)fps;
}

static void
produce(void* arg)
{
  struct camera_source* c = arg;
  const int64_t window = offset_ns(c->buffers, c->fps);
  c->stats.start_ns = platform_monotonic_ns();
  for (size_t i = 0; i < c->frames; ++i) {
    const int64_t due = c->stats.start_ns + offset_ns(i, c->fps);
    int64_t now = platform_monotonic_ns();
    while (now < due) {
      platform_sleep_ns(due - now);
      now = platform_monotonic_ns();
    }

    const size_t slot = i % c->buffers;
    platform_mutex_lock(c->mutex);
    const int64_t late = platform_monotonic_ns() - due;
    if (late > c->stats.max_lateness_ns)
      c->stats.max_lateness_ns = late;
    if (late > window)
      c->stats.stop = CAMERA_PRODUCER_LATE;
    else if (i - c->released == c->buffers || c->slots[slot].returned_ns > due)
      c->stats.stop = CAMERA_POOL_EXHAUSTED;
    if (c->cancel || c->stats.stop != CAMERA_COMPLETE) {
      platform_mutex_unlock(c->mutex);
      break;
    }
    const size_t used = i + 1 - c->released;
    if (used > c->stats.peak_used)
      c->stats.peak_used = used;
    platform_mutex_unlock(c->mutex);

    memcpy(c->pool + slot * c->frame_bytes,
           c->pattern + (i % c->pattern_frames) * c->frame_bytes,
           c->frame_bytes);
    platform_mutex_lock(c->mutex);
    c->slots[slot].ready_ns = platform_monotonic_ns();
    ++c->stats.produced;
    platform_cond_broadcast(c->changed);
    platform_mutex_unlock(c->mutex);
  }
  platform_mutex_lock(c->mutex);
  c->finished = 1;
  platform_cond_broadcast(c->changed);
  platform_mutex_unlock(c->mutex);
}

struct camera_source*
camera_start(const void* pattern,
             size_t pattern_frames,
             size_t frame_bytes,
             size_t buffers,
             size_t frames,
             size_t fps)
{
  if (!pattern || !pattern_frames || !frame_bytes || !buffers || !frames ||
      !fps || fps > 1000000000 || buffers > SIZE_MAX / frame_bytes ||
      pattern_frames > SIZE_MAX / frame_bytes ||
      buffers > INT64_MAX / 1000000000 || frames > INT64_MAX / 1000000000)
    return NULL;
  struct camera_source* c = calloc(1, sizeof(*c));
  if (!c)
    return NULL;
  c->pattern = pattern;
  c->pattern_frames = pattern_frames;
  c->frame_bytes = frame_bytes;
  c->buffers = buffers;
  c->frames = frames;
  c->fps = fps;
  c->slots = calloc(buffers, sizeof(*c->slots));
  c->pool = malloc(buffers * frame_bytes);
  c->mutex = platform_mutex_new();
  c->changed = platform_cond_new();
  if (c->slots && c->pool && c->mutex && c->changed) {
    platform_touch_pages(c->pool, buffers * frame_bytes);
    c->thread = platform_thread_start(produce, c);
  }
  if (!c->thread) {
    camera_destroy(c);
    return NULL;
  }
  return c;
}

int
camera_next(struct camera_source* c, struct camera_frame* frame)
{
  platform_mutex_lock(c->mutex);
  while (c->released == c->stats.produced && !c->finished)
    platform_cond_wait(c->changed, c->mutex);
  int ready = c->released < c->stats.produced;
  if (ready) {
    const size_t slot = c->released % c->buffers;
    *frame =
      (struct camera_frame){ c->pool + slot * c->frame_bytes,
                             c->stats.start_ns + offset_ns(c->released, c->fps),
                             c->slots[slot].ready_ns };
  }
  platform_mutex_unlock(c->mutex);
  return ready;
}

int64_t
camera_release(struct camera_source* c)
{
  platform_mutex_lock(c->mutex);
  const int64_t now = platform_monotonic_ns();
  c->slots[c->released % c->buffers].returned_ns = now;
  ++c->released;
  platform_mutex_unlock(c->mutex);
  return now;
}

int
camera_join(struct camera_source* c, struct camera_stats* stats)
{
  const int error = platform_thread_join(c->thread);
  c->thread = NULL;
  *stats = c->stats;
  return error;
}

void
camera_destroy(struct camera_source* c)
{
  if (!c)
    return;
  if (c->thread) {
    platform_mutex_lock(c->mutex);
    c->cancel = 1;
    platform_mutex_unlock(c->mutex);
    platform_thread_join(c->thread);
  }
  platform_cond_free(c->changed);
  platform_mutex_free(c->mutex);
  free(c->pool);
  free(c->slots);
  free(c);
}
