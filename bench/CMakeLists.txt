# add_bench(NAME source.c [LIBS ...])
#   Creates a benchmark executable with warnings and nix rpath.
function(add_bench TGT SOURCE_FILE)
    add_executable(${TGT} ${SOURCE_FILE})
    target_link_libraries(${TGT} PRIVATE warnings ${ARGN})
    set_nix_rpath(${TGT})
endfunction()

add_library(bench_memory STATIC bench_memory.c bench_memory.h)
target_include_directories(bench_memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bench_memory PRIVATE warnings)

add_library(bench_input STATIC bench_input.c bench_input.h)
target_include_directories(bench_input PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bench_input PUBLIC dtype writer platform PRIVATE warnings)

# bench_util: static library with pipeline benchmark infrastructure
add_library(
    bench_util
    STATIC
    bench_util.c
    bench_util.h
    bench_gpu.h
    sink_discard.c
    sink_discard.h
    sink_throttled.c
    sink_throttled.h
    sink_metering.c
    sink_metering.h
    bench_zarr.c
    bench_zarr.h
    bench_parse.c
    bench_parse.h
    bench_report.c
    bench_report.h
    bench_measurement.c
    bench_measurement.h
)
target_include_directories(bench_util PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    bench_util
    PUBLIC
        bench_memory
        bench_input
        stream_cpu
        zarr_array
        ngff_multiscale
        zarr_group
        zarr_metadata
        store_fs
        store_s3
        store_api
        lod_plan
        dimension
        format_bytes
        test_data
    PRIVATE warnings
)

if(CHUCKY_ENABLE_GPU)
    target_sources(bench_util PRIVATE bench_gpu.cuda.c)
    target_link_libraries(
        bench_util
        PUBLIC stream CUDA::cuda_driver CUDA::cudart_static
    )
else()
    target_sources(bench_util PRIVATE bench_gpu.none.c)
endif()

# bench_stream: per-scenario, per-mode executables
set(BENCH_STREAM_SOURCES
    bench_stream_microscopy.c
    bench_stream_256cube_single.c
    bench_stream_256cube_multiscale.c
    bench_stream_256cube_multiscale_dim0.c
    bench_stream_orca2_single.c
    bench_stream_orca2_multiscale.c
    bench_stream_orca2_multiscale_dim0.c
    bench_stream_medfmt_single.c
    bench_stream_medfmt_multiscale.c
    bench_stream_medfmt_multiscale_dim0.c
    bench_stream_smallepoch_single.c
    bench_stream_smallepoch_4shards.c
    bench_stream_aqz_single.c
)

# Two streams share one GPU, so there is nothing to run without one.
if(CHUCKY_ENABLE_GPU)
    list(APPEND BENCH_STREAM_SOURCES bench_stream_256cube_two_streams.c)
endif()

foreach(src IN LISTS BENCH_STREAM_SOURCES)
    string(REPLACE ".c" "" target ${src})
    add_bench(${target} ${src} bench_util Zstd::Zstd)
endforeach()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME test-bench-cli
        COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_cli.py
            $<TARGET_FILE:bench_stream_smallepoch_single>
            $<TARGET_FILE:bench_stream_microscopy>
    )
endif()

add_bench(test_bench_coverage test_bench_coverage.c bench_util Zstd::Zstd)
add_test(NAME test-bench_coverage COMMAND test_bench_coverage)
add_library(camera_source STATIC camera_source.c camera_source.h)
target_link_libraries(camera_source PRIVATE warnings platform)
add_bench(bench_buffered_writer bench_buffered_writer.c bench_util camera_source)
add_bench(test_camera_source test_camera_source.c camera_source)
add_test(NAME test-camera_source COMMAND test_camera_source)
set_tests_properties(test-camera_source PROPERTIES TIMEOUT 30)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_bench(test_bench_report test_bench_report.c bench_util Zstd::Zstd)
    add_bench(test_bench_multiscale test_bench_multiscale.c bench_util Zstd::Zstd)
    add_test(
        NAME test-bench_report
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_bench_report.py
            $<TARGET_FILE:test_bench_report>
    )
    add_bench(test_bench_reset test_bench_reset.c
        bench_util test_shard_sink test_shard_verify Zstd::Zstd
    )
    set(MEASUREMENT_BACKENDS cpu)
    if(CHUCKY_ENABLE_GPU)
        list(APPEND MEASUREMENT_BACKENDS gpu)
    endif()
    foreach(backend IN LISTS MEASUREMENT_BACKENDS)
        add_test(
            NAME test-camera_replay_${backend}
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_camera_replay.py
                $<TARGET_FILE:bench_buffered_writer> ${backend}
        )
        add_test(
            NAME test-bench_image_readback_${backend}
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_bench_image_readback.py
                $<TARGET_FILE:bench_stream_microscopy> ${backend}
        )
        set_tests_properties(test-bench_image_readback_${backend}
            PROPERTIES TIMEOUT 600)
        add_test(
            NAME test-bench_images_${backend}
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_bench_images.py
                $<TARGET_FILE:bench_stream_microscopy> ${backend}
        )
        add_test(
            NAME test-bench_reset_${backend}
            COMMAND test_bench_reset ${backend}
        )
        add_test(
            NAME test-bench_measurement_${backend}
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_bench_measurement.py
                $<TARGET_FILE:bench_stream_smallepoch_single> ${backend}
                $<TARGET_FILE:test_bench_multiscale>
        )
    endforeach()
endif()
