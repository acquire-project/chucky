#include "camera_source.h"

#include <stdio.h>
#include <string.h>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);          \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int
main(void)
{
  const unsigned char pattern[][3] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } };
  struct camera_source* camera =
    camera_start(pattern, 3, sizeof(pattern[0]), 2, 5, 4);
  REQUIRE(camera);
  struct camera_frame first, second;
  REQUIRE(camera_next(camera, &first));
  REQUIRE(!memcmp(first.data, pattern[0], 3));

  struct camera_stats stats;
  REQUIRE(!camera_join(camera, &stats));
  REQUIRE(stats.stop == CAMERA_POOL_EXHAUSTED);
  REQUIRE(stats.produced == 2);
  REQUIRE(stats.peak_used == 2);
  REQUIRE(first.due_ns == stats.start_ns);
  REQUIRE(first.ready_ns >= first.due_ns);
  REQUIRE(!memcmp(first.data, pattern[0], 3));
  REQUIRE(camera_release(camera) >= stats.start_ns + 500000000);
  REQUIRE(camera_next(camera, &second));
  REQUIRE(second.due_ns - first.due_ns == 250000000);
  REQUIRE(second.ready_ns >= second.due_ns);
  REQUIRE(first.data != second.data);
  REQUIRE(!memcmp(second.data, pattern[1], 3));
  camera_release(camera);
  REQUIRE(!camera_next(camera, &second));
  camera_destroy(camera);

  camera = camera_start(pattern, 3, sizeof(pattern[0]), 2, 5, 4);
  REQUIRE(camera);
  for (size_t i = 0; i < 5; ++i) {
    struct camera_frame frame;
    REQUIRE(camera_next(camera, &frame));
    REQUIRE(!memcmp(frame.data, pattern[i % 3], 3));
    REQUIRE(camera_release(camera) >= frame.ready_ns);
  }
  REQUIRE(!camera_next(camera, &second));
  REQUIRE(!camera_join(camera, &stats));
  REQUIRE(stats.stop == CAMERA_COMPLETE);
  REQUIRE(stats.produced == 5);
  camera_destroy(camera);
  return 0;
}
