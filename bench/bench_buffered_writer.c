// Compare direct and buffered frame appends using the same tile-stream layout.
#include "bench_gpu.h"
#include "camera_source.h"
#include "dimension.h"
#include "platform/platform.h"
#include "sink_discard.h"
#include "stream.cpu.h"
#include "writer.buffered.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct observed_writer
{
  struct writer writer;
  struct writer* downstream;
  int64_t* submitted;
  double* downstream_ms;
  double* completion_ms;
  double* submission_to_forward_ms;
  size_t frame_bytes;
  size_t frames;
  size_t frame;
  size_t calls;
  size_t call_capacity;
  size_t bytes;
  size_t max_batch_bytes;
};

static struct writer_result
observed_append(struct writer* self, struct slice input)
{
  struct observed_writer* o = (struct observed_writer*)self;
  const size_t bytes =
    (const unsigned char*)input.end - (const unsigned char*)input.beg;
  if (!bytes || bytes > o->frames * o->frame_bytes - o->bytes)
    return writer_error_at(input.beg, input.end);
  if (o->calls == o->call_capacity) {
    if (o->call_capacity > SIZE_MAX / 2 / sizeof(*o->downstream_ms))
      return writer_error_at(input.beg, input.end);
    size_t capacity = o->call_capacity * 2;
    double* values = realloc(o->downstream_ms, capacity * sizeof(*values));
    if (!values)
      return writer_error_at(input.beg, input.end);
    o->downstream_ms = values;
    o->call_capacity = capacity;
  }
  const int64_t start = platform_monotonic_ns();
  struct writer_result r = writer_append_wait(o->downstream, input);
  const int64_t end = platform_monotonic_ns();
  o->downstream_ms[o->calls++] = (end - start) * 1e-6;
  if (r.error)
    return r;
  // A byte-limited call may start or end inside a benchmark frame. Record its
  // first byte's start once, and completion only when its last byte returns.
  const size_t first =
    o->bytes / o->frame_bytes + (o->bytes % o->frame_bytes != 0);
  const size_t last = (o->bytes + bytes - 1) / o->frame_bytes;
  for (size_t frame = first; frame <= last; ++frame)
    o->submission_to_forward_ms[frame] = (start - o->submitted[frame]) * 1e-6;
  if (bytes > o->max_batch_bytes)
    o->max_batch_bytes = bytes;
  o->bytes += bytes;
  for (; o->frame < o->bytes / o->frame_bytes; ++o->frame)
    o->completion_ms[o->frame] = (end - o->submitted[o->frame]) * 1e-6;
  return r;
}

static struct writer_result
observed_flush(struct writer* self)
{
  return writer_flush(((struct observed_writer*)self)->downstream);
}

static struct writer_result
observed_close(struct writer* self)
{
  return writer_close(((struct observed_writer*)self)->downstream);
}

static int
compare(const void* a, const void* b)
{
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static size_t
percentile_index(size_t count, unsigned percent, int camera_replay)
{
  if (camera_replay)
    return (size_t)(((uint64_t)count * percent - 1) / 100);
  return percent == 50 ? count / 2
                       : (size_t)((uint64_t)(count - 1) * percent / 100);
}

static double
gib_per_second(size_t bytes, double ns)
{
  return ns > 0 ? (double)bytes / ns * (1e9 / 1073741824.0) : 0;
}

static void
distribution(const char* name, double* values, size_t n, int camera_replay)
{
  if (!n) {
    printf("\"%s_ms\":null", name);
    return;
  }
  qsort(values, n, sizeof(*values), compare);
  printf("\"%s_ms\":{\"p50\":%.6f,\"p95\":%.6f,\"p99\":%.6f,\"max\":%.6f}",
         name,
         values[percentile_index(n, 50, camera_replay)],
         values[percentile_index(n, 95, camera_replay)],
         values[percentile_index(n, 99, camera_replay)],
         values[n - 1]);
}

static int
number(const char* text, size_t* value)
{
  char* end;
  errno = 0;
  unsigned long long n = strtoull(text, &end, 10);
  if (errno || *text < '0' || *text > '9' || *end || n > SIZE_MAX)
    return 1;
  *value = (size_t)n;
  return 0;
}

int
main(int argc, char** argv)
{
  int gpu = 0;
  struct codec_config codec = { .id = CODEC_NONE };
  const char* codec_name = "none";
  size_t frames = 2048, fps = 0, side = 1024, threads = 4;
  size_t buffer_bytes = 0, drain_bytes = 0, camera_buffers = 0;
  for (int i = 1; i < argc; ++i) {
    if (i + 1 >= argc)
      goto usage;
    const char* key = argv[i];
    const char* value = argv[++i];
    if (!strcmp(key, "--backend")) {
      if (strcmp(value, "cpu") && strcmp(value, "gpu"))
        goto usage;
      gpu = !strcmp(value, "gpu");
    } else if (!strcmp(key, "--codec")) {
      if (strcmp(value, "none") && strcmp(value, "zstd"))
        goto usage;
      codec_name = value;
      codec.id = !strcmp(value, "none") ? CODEC_NONE : CODEC_ZSTD;
    } else if (!strcmp(key, "--camera-buffers")) {
      if (number(value, &camera_buffers) || !camera_buffers)
        goto usage;
    } else {
      size_t* out = !strcmp(key, "--frames")         ? &frames
                    : !strcmp(key, "--fps")          ? &fps
                    : !strcmp(key, "--buffer-bytes") ? &buffer_bytes
                    : !strcmp(key, "--drain-bytes")  ? &drain_bytes
                    : !strcmp(key, "--side")         ? &side
                    : !strcmp(key, "--threads")      ? &threads
                                                     : NULL;
      if (!out || number(value, out))
        goto usage;
    }
  }
  if (!frames || frames > 10000000 || !threads || threads > 1024 ||
      side < 256 || side > 4096 || side % 256 || fps > 1000000 ||
      drain_bytes > buffer_bytes || buffer_bytes % sizeof(uint16_t) ||
      drain_bytes % sizeof(uint16_t) || (camera_buffers && !fps))
    goto usage;

  const size_t frame_bytes = side * side * sizeof(uint16_t);
  if (frames > SIZE_MAX / frame_bytes ||
      camera_buffers > SIZE_MAX / frame_bytes)
    goto usage;
  const size_t pattern_frames = 64;
  uint16_t* pattern = malloc(pattern_frames * frame_bytes);
  int64_t* submitted = calloc(frames, sizeof(*submitted));
  double* caller = calloc(frames, sizeof(*caller));
  double* completion = calloc(frames, sizeof(*completion));
  double* submission_to_forward =
    calloc(frames, sizeof(*submission_to_forward));
  double* lateness = calloc(frames, sizeof(*lateness));
  double* buffer_return =
    camera_buffers ? calloc(frames, sizeof(*buffer_return)) : NULL;
  struct camera_source* camera = NULL;
  struct camera_stats camera_stats = { 0 };
  struct tile_stream_cpu* cpu = NULL;
  struct tile_stream_gpu* device = NULL;
  struct buffered_writer* buffered = NULL;
  int error = 1;
  struct observed_writer observed = {
    .writer = { observed_append, observed_flush, observed_close },
    .submitted = submitted,
    .downstream_ms = calloc(frames, sizeof(double)),
    .completion_ms = completion,
    .submission_to_forward_ms = submission_to_forward,
    .frame_bytes = frame_bytes,
    .frames = frames,
    .call_capacity = frames,
  };
  if (!pattern || !submitted || !caller || !observed.downstream_ms ||
      !completion || !submission_to_forward || !lateness ||
      (camera_buffers && !buffer_return))
    goto cleanup;
  // A deterministic spatial/temporal pattern; generation stays outside timing.
  for (size_t t = 0; t < pattern_frames; ++t)
    for (size_t y = 0; y < side; ++y)
      for (size_t x = 0; x < side; ++x)
        pattern[(t * side + y) * side + x] = (uint16_t)(x ^ y ^ (t * 127));

  struct dimension dims[3];
  dims_create(dims, "tyx", (uint64_t[]){ 0, side, side });
  dims_set_chunk_sizes(dims, 3, (uint64_t[]){ 1, 256, 256 });
  dims[0].chunks_per_shard = 32;
  dims_set_shard_counts(dims, 3, (uint64_t[]){ 0, 1, 1 });
  const struct tile_stream_configuration config = {
    .buffer_capacity_bytes = 8 * frame_bytes,
    .dtype = dtype_u16,
    .rank = 3,
    .dimensions = dims,
    .codec = codec,
    .epochs_per_batch = 32,
    .max_threads = (int)threads,
  };
  struct discard_shard_sink sink;
  discard_shard_sink_init(&sink);
  if (gpu) {
    if (!bench_gpu_enabled() || bench_gpu_context_create())
      goto cleanup;
    device = bench_gpu_create(&config, &sink.base);
    if (!device)
      goto cleanup;
  } else {
    cpu = tile_stream_cpu_create(&config, &sink.base);
    if (!cpu)
      goto cleanup;
  }
  observed.downstream =
    gpu ? bench_gpu_writer(device) : tile_stream_cpu_writer(cpu);
  struct writer* writer = &observed.writer;
  if (buffer_bytes) {
    buffered = buffered_writer_create(
      writer, &(struct buffered_writer_config){ buffer_bytes, drain_bytes });
    if (!buffered)
      goto cleanup;
    writer = buffered_writer_as_writer(buffered);
  }
  if (camera_buffers) {
    camera = camera_start(
      pattern, pattern_frames, frame_bytes, camera_buffers, frames, fps);
    if (!camera)
      goto cleanup;
  }
  int64_t start = platform_monotonic_ns();
  size_t accepted = 0;
  for (; accepted < frames; ++accepted) {
    struct camera_frame frame;
    int64_t now;
    if (camera) {
      if (!camera_next(camera, &frame))
        break;
      now = platform_monotonic_ns();
    } else {
      frame.due_ns =
        start + (fps ? (int64_t)(accepted * 1000000000ull / fps) : 0);
      frame.data = (const unsigned char*)pattern +
                   (accepted % pattern_frames) * frame_bytes;
      now = platform_monotonic_ns();
      while (fps && now < frame.due_ns) {
        platform_sleep_ns(frame.due_ns - now);
        now = platform_monotonic_ns();
      }
    }
    submitted[accepted] = now;
    lateness[accepted] = fps ? (now - frame.due_ns) * 1e-6 : 0;
    struct writer_result r = writer_append_wait(
      writer, (struct slice){ frame.data, frame.data + frame_bytes });
    const int64_t end = platform_monotonic_ns();
    caller[accepted] = (end - now) * 1e-6;
    if (r.error)
      goto cleanup;
    if (camera)
      buffer_return[accepted] =
        (camera_release(camera) - frame.ready_ns) * 1e-6;
  }
  if (camera) {
    if (camera_join(camera, &camera_stats) || camera_stats.produced != accepted)
      goto cleanup;
    start = camera_stats.start_ns;
  }
  const int64_t appended = platform_monotonic_ns();
  if (writer_flush(writer).error || writer_close(writer).error)
    goto cleanup;
  const int64_t done = platform_monotonic_ns();
  struct buffered_writer_stats stats = { 0 };
  if (buffered)
    stats = buffered_writer_get_stats(buffered);
  int destroy_error = buffered_writer_destroy(buffered);
  buffered = NULL;
  if (destroy_error || observed.frame != accepted)
    goto cleanup;
  const size_t mid = accepted / 2;
  const double second_half_ns =
    mid ? (double)(done - submitted[mid - 1]) - caller[mid - 1] * 1e6
        : (double)(done - start);
  printf("{\"backend\":\"%s\",\"codec\":\"%s\",\"frames\":%zu,\"fps\":%zu,"
         "\"frame_bytes\":%zu,\"capacity_bytes\":%zu,\"max_drain_bytes\":%zu,"
         "\"threads\":%zu,"
         "\"wall_s\":%.6f,\"gib_s\":%.6f,\"second_half_gib_s\":%.6f,"
         "\"flush_ms\":%.6f,",
         gpu ? "gpu" : "cpu",
         codec_name,
         frames,
         fps,
         frame_bytes,
         buffer_bytes,
         drain_bytes ? drain_bytes : buffer_bytes,
         threads,
         (done - start) * 1e-9,
         gib_per_second(accepted * frame_bytes, (double)(done - start)),
         gib_per_second((accepted - mid) * frame_bytes, second_half_ns),
         (done - appended) * 1e-6);
  if (camera) {
    const char* stop =
      camera_stats.stop == CAMERA_POOL_EXHAUSTED  ? "pool_exhausted"
      : camera_stats.stop == CAMERA_PRODUCER_LATE ? "producer_late"
                                                  : "complete";
    printf(
      "\"camera_buffers\":%zu,\"accepted_frames\":%zu,\"camera_stop\":\"%s\","
      "\"peak_camera_buffers\":%zu,\"producer_max_lateness_ms\":%.6f,",
      camera_buffers,
      accepted,
      stop,
      camera_stats.peak_used,
      camera_stats.max_lateness_ns * 1e-6);
    distribution("buffer_return", buffer_return, accepted, camera != NULL);
    printf(",");
  }
  distribution("caller", caller, accepted, camera != NULL);
  printf(",");
  distribution(
    "downstream", observed.downstream_ms, observed.calls, camera != NULL);
  printf(",");
  distribution("completion", completion, accepted, camera != NULL);
  printf(",");
  distribution(
    "submission_to_forward", submission_to_forward, accepted, camera != NULL);
  printf(",");
  distribution("lateness", lateness, accepted, camera != NULL);
  printf(",\"downstream_calls\":%zu,\"max_batch_bytes\":%zu,"
         "\"peak_pending_bytes\":%zu,"
         "\"backpressure_ms\":%.6f,\"abandoned_bytes\":%llu}\n",
         observed.calls,
         observed.max_batch_bytes,
         stats.peak_pending_bytes,
         stats.backpressure_ns * 1e-6,
         (unsigned long long)stats.abandoned_bytes);
  error = 0;
cleanup:
  camera_destroy(camera);
  error |= buffered_writer_destroy(buffered);
  if (cpu)
    tile_stream_cpu_destroy(cpu);
  if (device)
    bench_gpu_destroy(device);
  if (gpu)
    bench_gpu_context_destroy();
  free(buffer_return);
  free(lateness);
  free(completion);
  free(submission_to_forward);
  free(observed.downstream_ms);
  free(caller);
  free(submitted);
  free(pattern);
  return error;
usage:
  fprintf(
    stderr,
    "Usage: %s [--backend cpu|gpu] [--codec none|zstd] "
    "[--frames N] [--fps N] [--buffer-bytes N] [--drain-bytes N] "
    "[--side N] [--threads N] [--camera-buffers N]\n"
    "camera-buffers: positive slot count for independent replay, requires fps "
    "> 0.\n"
    "fps=0: unpaced; buffer-bytes=0: direct; drain-bytes=0: up to capacity.\n"
    "Buffer and drain sizes must be multiples of sizeof(uint16_t).\n"
    "side: multiple of 256, 256..4096.\n"
    "See docs/benchmarks/camera-replay.md for camera timing and JSON fields.\n",
    argv[0]);
  return 2;
}
