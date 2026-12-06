# add_test_exe(NAME source.c [LIBS ...])
#   Creates a test executable with warnings, nix rpath, and registers it with ctest.
function(add_test_exe TGT SOURCE_FILE)
    add_executable(${TGT} ${SOURCE_FILE})
    target_link_libraries(${TGT} PRIVATE warnings ${ARGN})
    set_nix_rpath(${TGT})
    add_test(NAME "test-${TGT}" COMMAND ${TGT})
endfunction()

# add_test_lib(TARGET sources...)
#   Creates a STATIC library, exposes its headers, and links warnings.
function(add_test_lib TARGET)
    add_library(${TARGET} STATIC ${ARGN})
    target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${TARGET} PRIVATE warnings)
endfunction()

# GPU-only wrappers: no-op when CHUCKY_ENABLE_GPU is OFF.
# Both accept: TARGET sources... [LINKS libs...]
function(add_gpu_test_exe TGT)
    if(CHUCKY_ENABLE_GPU)
        cmake_parse_arguments(ARG "" "" "LINKS" ${ARGN})
        add_test_exe(${TGT} ${ARG_UNPARSED_ARGUMENTS} ${ARG_LINKS})
    endif()
endfunction()

function(add_gpu_test_lib TARGET)
    if(CHUCKY_ENABLE_GPU)
        cmake_parse_arguments(ARG "" "" "LINKS" ${ARGN})
        add_test_lib(${TARGET} ${ARG_UNPARSED_ARGUMENTS})
        if(ARG_LINKS)
            target_link_libraries(${TARGET} PUBLIC ${ARG_LINKS})
        endif()
    endif()
endfunction()

# Index operations utility library (shared between tests)
add_test_lib(index_ops_util index.ops.util.c)
target_link_libraries(index_ops_util PUBLIC index_ops stream_config)

# Morton/LOD CPU reference library (shared between tests)
add_test_lib(morton_util morton.util.c morton.util.h)
target_link_libraries(morton_util PUBLIC lod_plan index_ops)

# Fake io backend for the scheduler tests
add_test_lib(test_io_backend_fake test_io_backend_fake.c test_io_backend_fake.h)
target_link_libraries(test_io_backend_fake PUBLIC io_scheduler platform)

# Filesystem io that can be made to fail or block, for the drain tests
add_test_lib(test_io_faults test_io_faults.c test_io_faults.h)
target_link_libraries(
    test_io_faults
    PUBLIC shard_pool_fs store_fs io_scheduler platform strbuf chucky_log
)

# Shared test shard sink (multi-shard-safe)
add_test_lib(test_shard_sink test_shard_sink.c test_shard_sink.h)
target_link_libraries(test_shard_sink PUBLIC writer)

# A private build of the multiarray constructor lets the publication tests
# fail its descriptor allocation without replacing the process allocator.
add_test_lib(test_multiarray_cpu_fault ../src/multiarray/stream.c)
target_include_directories(
    test_multiarray_cpu_fault PRIVATE ${PROJECT_SOURCE_DIR}/src
)
target_compile_definitions(
    test_multiarray_cpu_fault PRIVATE CHUCKY_TEST_MULTIARRAY_DESCRIPTOR_ALLOC
)
target_link_libraries(
    test_multiarray_cpu_fault
    PUBLIC stream_config transpose_cpu pipeline_cpu threadpool
           dimension shard_delivery chucky_log
)

add_gpu_test_lib(
    test_multiarray_gpu_fault ../src/multiarray/stream.gpu.c
    LINKS stream chucky_log
)
if(CHUCKY_ENABLE_GPU)
    target_include_directories(
        test_multiarray_gpu_fault PRIVATE ${PROJECT_SOURCE_DIR}/src
    )
    target_compile_definitions(
        test_multiarray_gpu_fault PRIVATE CHUCKY_TEST_MULTIARRAY_DESCRIPTOR_ALLOC
    )
endif()

# Test-only counting sink shim (wraps a sink, counts copy vs zero-copy paths)
add_test_lib(test_counting_sink test_counting_sink.c test_counting_sink.h)
target_link_libraries(test_counting_sink PUBLIC writer)

# Shared GPU test helpers (fill, config builder)
add_gpu_test_lib(test_gpu_helpers test_gpu_helpers.c test_gpu_helpers.h LINKS stream CUDA::cuda_driver)

# Shared shard verification helpers (index parse, decompress+verify)
add_test_lib(test_shard_verify test_shard_verify.c test_shard_verify.h)
target_link_libraries(test_shard_verify PUBLIC chucky_log crc32c Zstd::Zstd)

# Shared voxel coordinate encoding helpers
add_test_lib(test_voxel_encode test_voxel_encode.c test_voxel_encode.h)

# Shared zarr sink test helpers (store + pool + array/multiscale setup)
add_test_lib(test_zarr_helpers test_zarr_helpers.c test_zarr_helpers.h)
target_link_libraries(
    test_zarr_helpers
    PUBLIC
        zarr_array
        ngff_multiscale
        zarr_group
        zarr_metadata
        store_fs
        store_api
        writer
        lod_plan
        dimension
        chucky_log
)

# Threadpool unit tests
add_test_exe(test_threadpool test_threadpool.c threadpool platform)
add_test_exe(test_buffered_writer test_buffered_writer.c writer platform chucky_log)
set_tests_properties(test-test_buffered_writer PROPERTIES TIMEOUT 30)

# Index operations unit tests (pure CPU)
add_test_exe(test_index_ops test_index_ops.c index_ops chucky_log)

# Standalone transpose kernel test
add_gpu_test_exe(test_transpose test_transpose.c LINKS CUDA::cuda_driver CUDA::cudart_static stream index_ops_util)

# CPU transpose test (no CUDA)
add_test_exe(test_transpose_cpu test_transpose_cpu.c transpose_cpu threadpool index_ops_util chucky_log)
add_test_exe(test_packed_input_cpu test_packed_input.c stream_cpu multiarray_cpu test_shard_sink test_shard_verify)
add_test_exe(test_scatter_lut_cpu test_scatter_lut.c lod_cpu index_ops_util)
add_gpu_test_exe(test_scatter_lut_gpu test_scatter_lut.c LINKS lod index_ops_util CUDA::cuda_driver CUDA::cudart_static)
add_gpu_test_exe(test_packed_input_gpu test_packed_input.c LINKS stream multiarray_gpu test_shard_sink test_shard_verify CUDA::cuda_driver CUDA::cudart_static)
if(CHUCKY_ENABLE_GPU)
    target_compile_definitions(test_packed_input_gpu PRIVATE TEST_GPU)
    target_compile_definitions(test_scatter_lut_gpu PRIVATE TEST_GPU)
endif()

# CPU compress test (no CUDA)
add_test_exe(test_compress_cpu test_compress_cpu.c compress_cpu threadpool chucky_log)

# CUDA-free coverage for the GPU host-copy stage's span and host-run contracts.
add_test_exe(test_host_batch test_host_batch.c
    shard_delivery stream_config test_shard_sink chucky_log
)

add_gpu_test_exe(test_memcpy_sampling_gpu test_memcpy_sampling_gpu.c
    LINKS multiarray_gpu stream test_shard_sink test_shard_verify
          CUDA::cuda_driver CUDA::cudart_static
)
if(CHUCKY_ENABLE_GPU)
    set_tests_properties(test-test_memcpy_sampling_gpu PROPERTIES TIMEOUT 60)
endif()

# CPU LOD test (no CUDA)
add_test_exe(test_lod_cpu test_lod_cpu.c lod_cpu compress_cpu morton_util threadpool platform chucky_log)

# CPU stream end-to-end test (no CUDA)
add_test_exe(test_stream_cpu test_stream_cpu.c stream_cpu writer test_shard_sink chucky_log)

# Regression: writer_flush propagates sink->flush errors.
add_test_exe(test_sink_flush_error test_sink_flush_error.c stream_cpu writer test_shard_sink chucky_log)

# Regression: writer_flush cascades through ngff_multiscale to child arrays.
add_test_exe(test_ngff_flush_cascade test_ngff_flush_cascade.c stream_cpu writer ngff_multiscale zarr_array zarr_group store_fs store_api test_platform chucky_log)

# CPU multi-array stream test (no CUDA)
add_test_exe(test_multiarray_cpu test_multiarray_cpu.c multiarray_cpu stream_cpu writer test_shard_sink chucky_log)

# GPU multi-array stream test
add_gpu_test_exe(test_multiarray_gpu test_multiarray_gpu.c LINKS CUDA::cuda_driver CUDA::cudart_static multiarray_gpu stream writer test_shard_sink Blosc::Blosc)
# A cross-array ordering cycle would otherwise strand the GPU test runner.
if(CHUCKY_ENABLE_GPU)
    set_tests_properties(test-test_multiarray_gpu PROPERTIES TIMEOUT 60)
endif()

# CPU stream with n_append > 1 (no CUDA)
add_test_exe(test_multi_append test_multi_append.c stream_cpu writer test_shard_sink chucky_log)

# CPU stream + zarr store integration (exercises async IO fencing)
add_test_exe(test_cpu_zarr_fs test_cpu_zarr_fs.c stream_cpu test_zarr_helpers test_counting_sink writer Zstd::Zstd test_platform test_shard_verify)

# Zarr readback validation via zarr-python and TensorStore (requires uv)
add_test_exe(test_zarr_readback test_zarr_readback.c stream_cpu test_zarr_helpers writer test_platform chucky_log)
target_compile_definitions(
    test_zarr_readback
    PRIVATE SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test-test_zarr_readback PROPERTIES SKIP_RETURN_CODE 77)

# Full NGFF pyramid readback, sharing the fixture and codec matrix across backends.
add_test_exe(test_ngff_readback_cpu test_ngff_readback.c
    stream_cpu test_zarr_helpers writer test_platform chucky_log
)
target_compile_definitions(
    test_ngff_readback_cpu
    PRIVATE SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test-test_ngff_readback_cpu PROPERTIES TIMEOUT 180)

# The Python reader drives a native writer through checkpoints before close.
function(add_ngff_s3_readback BACKEND)
    set(TGT test_ngff_s3_writer_${BACKEND})
    add_executable(${TGT} test_ngff_s3_writer.c)
    target_link_libraries(${TGT} PRIVATE warnings test_zarr_helpers store_s3 writer
        chucky_log ${ARGN})
    set_nix_rpath(${TGT})
    add_test(NAME test-test_ngff_s3_readback_${BACKEND}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/test_ngff_s3_readback.py
            $<TARGET_FILE:${TGT}>)
    set_tests_properties(test-test_ngff_s3_readback_${BACKEND}
        PROPERTIES TIMEOUT 600)
endfunction()
add_ngff_s3_readback(cpu stream_cpu)

# Cross-validate GPU vs CPU (byte-exact shard comparison with CODEC_NONE)
add_gpu_test_exe(test_cross_validate test_cross_validate.c LINKS CUDA::cuda_driver CUDA::cudart_static stream stream_cpu writer test_data test_shard_verify)

# Test platform utilities
add_test_lib(test_platform test_platform.h test_platform.common.c)
add_platform_sources(test_platform)
target_link_libraries(test_platform PUBLIC Threads::Threads platform PRIVATE platform_io)
if(UNIX)
    add_test_exe(test_tmpdir test_tmpdir.c test_platform chucky_log)
endif()

# Shared test data generation library
add_test_lib(test_data test_data.c test_data.h)
target_link_libraries(test_data PUBLIC stream_config writer chucky_log)

# Tests with zstd
add_gpu_test_exe(test_stream          test_stream.c          LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd index_ops_util test_shard_sink test_gpu_helpers test_shard_verify test_voxel_encode)
add_gpu_test_exe(test_compress        test_compress.c        LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd Lz4::Lz4)
if(CHUCKY_ENABLE_GPU)
    add_gpu_test_exe(test_compress_blosc_gpu test_compress_blosc_gpu.c
        LINKS CUDA::cuda_driver CUDA::cudart_static stream Blosc::Blosc
    )
    add_gpu_test_exe(test_zarr_readback_gpu test_zarr_readback_gpu.c
        LINKS CUDA::cuda_driver CUDA::cudart_static stream test_zarr_helpers
              writer test_platform chucky_log
    )
    target_compile_definitions(
        test_zarr_readback_gpu
        PRIVATE SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(
        test-test_zarr_readback_gpu
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
    )
    add_gpu_test_exe(test_ngff_readback_gpu test_ngff_readback.c
        LINKS CUDA::cuda_driver CUDA::cudart_static stream test_zarr_helpers
              writer test_platform chucky_log
    )
    target_compile_definitions(
        test_ngff_readback_gpu
        PRIVATE TEST_NGFF_READBACK_GPU SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(test-test_ngff_readback_gpu PROPERTIES TIMEOUT 180)
    add_ngff_s3_readback(gpu stream CUDA::cuda_driver CUDA::cudart_static)
    target_compile_definitions(test_ngff_s3_writer_gpu PRIVATE TEST_NGFF_READBACK_GPU)
endif()

add_test_exe(test_json_writer test_json_writer.c zarr_metadata ngff_metadata attr_set json_validate strbuf chucky_log)
add_test_exe(test_bench_memory test_bench_memory.c bench_memory)
add_test_exe(test_bench_input test_bench_input.c bench_input test_data test_platform)
find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME test-bench_manifest
        COMMAND "${Python3_EXECUTABLE}" -m unittest discover
            -s "${PROJECT_SOURCE_DIR}/scripts/datasets" -p test_manifest.py
    )
endif()
add_test_exe(test_io_scheduler test_io_scheduler.c io_scheduler test_io_backend_fake test_platform chucky_log)
add_test_exe(test_filesystem_write test_filesystem_write.c filesystem_write chucky_log)
add_test_exe(test_host_output_pool test_host_output_pool.c host_output_pool test_platform chucky_log)
add_test_exe(test_host_batch_footer test_host_batch_footer.c
    shard_delivery shard_pool_fs host_output_pool test_platform chucky_log)
# A worker left held would hang rather than fail; bound it.
set_tests_properties(test-test_io_scheduler test-test_host_batch_footer
    PROPERTIES TIMEOUT 60)
add_test_exe(test_store_fs    test_store_fs.c    store_fs store_api zarr_group platform host_output_pool test_platform chucky_log test_io_faults)
# A worker left held would hang rather than fail; bound it.
set_tests_properties(test-test_store_fs PROPERTIES TIMEOUT 60)
add_test_exe(test_zarr_attribute test_zarr_attribute.c zarr_array zarr_group store_fs store_api stream_cpu writer test_platform chucky_log)
add_test_exe(test_ngff_attribute test_ngff_attribute.c ngff_multiscale store_fs store_api test_platform chucky_log)
add_test_exe(test_hcs_attribute test_hcs_attribute.c hcs store_fs store_api test_platform chucky_log)
add_test_exe(test_zarr_array  test_zarr_array.c  zarr_array zarr_group store_fs store_api test_platform chucky_log)
add_test_exe(test_ngff_multiscale test_ngff_multiscale.c ngff_multiscale zarr_group store_fs store_api test_platform chucky_log)
add_test_exe(test_metadata_publication test_metadata_publication.c ngff_multiscale zarr_array shard_delivery store_fs store_api json_validate test_platform chucky_log)
add_test_exe(test_hcs test_hcs.c hcs store_fs store_api test_platform chucky_log)

# OME-NGFF validation via ome-zarr-models (requires uv)
add_test_exe(test_ome_validate test_ome_validate.c hcs ngff_multiscale zarr_group store_fs store_api test_platform chucky_log)
target_compile_definitions(
    test_ome_validate
    PRIVATE SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_gpu_test_exe(test_zarr_fs_sink   test_zarr_fs_sink.c   LINKS CUDA::cuda_driver CUDA::cudart_static test_zarr_helpers stream Zstd::Zstd test_platform test_shard_verify test_voxel_encode)
if(CHUCKY_ENABLE_GPU)
    set_tests_properties(test-test_zarr_fs_sink PROPERTIES TIMEOUT 120)
endif()
add_gpu_test_exe(test_destroy_drain  test_destroy_drain.c  LINKS CUDA::cuda_driver CUDA::cudart_static stream zarr_array store_fs store_api shard_pool_fs platform test_platform Zstd::Zstd chucky_log test_io_faults test_zarr_helpers)
add_gpu_test_exe(test_flush_drain_gpu test_flush_drain_gpu.c LINKS CUDA::cuda_driver CUDA::cudart_static stream zarr_array store_fs store_api shard_pool_fs platform test_platform Zstd::Zstd chucky_log test_io_faults test_zarr_helpers)
add_gpu_test_exe(test_destroy_midstream test_destroy_midstream.c LINKS CUDA::cuda_driver CUDA::cudart_static stream zarr_array store_fs store_api shard_pool_fs platform test_platform Zstd::Zstd chucky_log test_io_faults test_zarr_helpers)
add_test_exe(test_flush_drain_cpu test_flush_drain_cpu.c stream_cpu zarr_array store_fs store_api shard_pool_fs platform writer test_platform chucky_log test_io_faults test_zarr_helpers)
# A worker left held would hang rather than fail; bound them.
set_tests_properties(test-test_flush_drain_cpu PROPERTIES TIMEOUT 60)
if(CHUCKY_ENABLE_GPU)
    set_tests_properties(
        test-test_destroy_drain
        test-test_flush_drain_gpu
        test-test_destroy_midstream
        PROPERTIES TIMEOUT 120
    )
endif()
add_test_exe(test_flush_error_drain_cpu test_flush_error_drain_cpu.c stream_cpu zarr_array store_fs store_api shard_pool_fs platform writer test_platform chucky_log test_io_faults test_zarr_helpers)
# A fence that never retires would hang rather than fail; bound it.
set_tests_properties(test-test_flush_error_drain_cpu PROPERTIES TIMEOUT 60)
add_test_exe(test_pending_bytes_fs test_pending_bytes_fs.c shard_pool_fs platform writer test_platform chucky_log test_io_faults)
# A worker left held would hang rather than fail; bound it.
set_tests_properties(test-test_pending_bytes_fs PROPERTIES TIMEOUT 60)
add_test_exe(test_shape_after_flush_cpu test_shape_after_flush_cpu.c stream_cpu test_shard_sink writer chucky_log)
add_test_exe(test_stall_metrics_cpu test_stall_metrics_cpu.c stream_cpu test_shard_sink writer platform chucky_log)
add_gpu_test_exe(test_shape_after_flush_gpu test_shape_after_flush_gpu.c LINKS CUDA::cuda_driver CUDA::cudart_static stream test_shard_sink writer chucky_log)
add_test_exe(test_stream_publication_cpu test_stream_publication.c
    stream_cpu test_multiarray_cpu_fault test_zarr_helpers test_shard_sink test_io_faults
    test_platform writer chucky_log
)
set_tests_properties(test-test_stream_publication_cpu PROPERTIES TIMEOUT 60)
add_gpu_test_exe(test_stream_publication_gpu test_stream_publication.c
    LINKS CUDA::cuda_driver CUDA::cudart_static stream test_multiarray_gpu_fault
          test_zarr_helpers test_shard_sink test_io_faults test_platform writer chucky_log
)
if(CHUCKY_ENABLE_GPU)
    target_compile_definitions(
        test_stream_publication_gpu
        PRIVATE TEST_STREAM_PUBLICATION_GPU
    )
    set_tests_properties(test-test_stream_publication_gpu PROPERTIES TIMEOUT 60)
endif()
add_gpu_test_exe(test_multiarray_flush_mock  test_multiarray_flush_mock.c  LINKS CUDA::cuda_driver CUDA::cudart_static multiarray_gpu stream writer chucky_log)
add_test_exe(test_zarr_s3_sink   test_zarr_s3_sink.c   test_zarr_helpers store_s3 platform_cmd)
add_test_exe(test_store_s3       test_store_s3.c       store_s3 store_api platform_cmd chucky_log)

add_gpu_test_exe(test_ingest       test_ingest.c       LINKS CUDA::cuda_driver CUDA::cudart_static stream index_ops_util)
add_gpu_test_exe(test_compress_agg test_compress_agg.c LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd test_gpu_helpers index_ops_util test_shard_verify)
add_gpu_test_exe(test_batch        test_batch.c        LINKS CUDA::cuda_driver CUDA::cudart_static stream test_shard_sink test_gpu_helpers test_shard_verify)
add_gpu_test_exe(test_d2h_deliver  test_d2h_deliver.c  LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd test_shard_sink test_gpu_helpers index_ops_util)
add_gpu_test_exe(test_flush_orch  test_flush_orchestration.c LINKS CUDA::cuda_driver CUDA::cudart_static stream test_shard_sink test_gpu_helpers)
add_test_exe(test_dimension   test_dimension.c   stream_config dimension chucky_log)
add_test_exe(test_lz4_warning test_lz4_warning.c stream_config dimension platform chucky_log)
add_test_exe(test_chucky_log  test_chucky_log.c  chucky_log)
add_test_exe(test_strbuf      test_strbuf.c      strbuf chucky_log)
add_test_exe(test_platform_memory test_platform_memory.c platform chucky_log)
add_test_exe(test_platform_threads test_platform_threads.c platform chucky_log)
add_test_exe(test_append_latency test_append_latency.c stream_config chucky_log)
add_gpu_test_exe(test_lod         test_lod.c         LINKS CUDA::cuda_driver CUDA::cudart_static lod lod_plan index_ops morton_util)
add_gpu_test_exe(test_lod_dtypes  test_lod_dtypes.cu LINKS CUDA::cuda_driver CUDA::cudart_static lod lod_plan)
add_gpu_test_exe(test_multiscale  test_multiscale.c  LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd test_data test_shard_sink)
add_gpu_test_exe(test_metrics     test_metrics.c     LINKS CUDA::cuda_driver CUDA::cudart_static stream Zstd::Zstd test_shard_sink)

add_subdirectory(experiments)

add_test_exe(test_platform_placement test_platform_placement.c platform chucky_log)
add_test_exe(test_platform_topology test_platform_topology.c platform test_platform chucky_log)
add_gpu_test_exe(test_gpu_placement test_gpu_placement.c
    LINKS stream multiarray_gpu test_shard_sink platform threadpool chucky_log
          CUDA::cuda_driver CUDA::cudart_static
)

add_test_exe(test_shard_preparation test_shard_preparation.c
    shard_pool_fs platform_io test_platform chucky_log)
add_test_exe(test_stream_preparation test_stream_preparation.c
    stream_cpu multiarray_cpu test_zarr_helpers test_shard_verify platform_io test_platform)
add_gpu_test_exe(test_stream_preparation_gpu test_stream_preparation.c
    LINKS stream multiarray_gpu test_zarr_helpers test_shard_verify platform_io test_platform CUDA::cuda_driver)
if(CHUCKY_ENABLE_GPU)
    target_compile_definitions(test_stream_preparation_gpu PRIVATE TEST_PREPARATION_GPU=1)
endif()
set_tests_properties(test-test_shard_preparation PROPERTIES TIMEOUT 30)
