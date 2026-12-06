# Camera replay in the buffered writer benchmark

This example models a camera with eight reusable frame buffers at 100 frames per
second and a 16 MiB writer queue.

```sh
bench_buffered_writer --fps 100 --camera-buffers 8 --buffer-bytes 16777216
```

A producer thread copies the benchmark pattern into the next camera slot at each
scheduled arrival. The writer consumes frames in order and returns each slot
after accepting the entire frame. Use `--buffer-bytes 0` to measure the direct
writer. Omitting `--camera-buffers` uses the original single-threaded submission
loop and JSON format.

The JSON field `frames` gives the requested count. Throughput and latency use
the `accepted_frames` prefix, including the drain in wall time. The
`buffer_return_ms` distribution measures time from a frame becoming ready until
its slot can be reused. Camera reports use nearest-rank percentiles. Empty
distributions are `null`. The field `peak_camera_buffers` counts the largest
number of camera buffers held at once.

A complete run reports `camera_stop` as `complete`. An arrival that needs a
still-occupied slot yields `pool_exhausted`. If the producer wakes more than a
whole pool of frame periods late, it reports `producer_late`. The worst producer
delay across attempted arrivals is `producer_max_lateness_ms`. Both early stops
drain all available frames and exit successfully. Writer failures exit with an
error.
