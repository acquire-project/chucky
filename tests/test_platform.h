#pragma once

#include <stdatomic.h>
#include <stddef.h>

#ifdef _WIN32
#define NULL_DEV "NUL"
#define TEST_TMPDIR_VAR "%CHUCKY_TEST_DIR%"
#else
#define NULL_DEV "/dev/null"
#define TEST_TMPDIR_VAR "$CHUCKY_TEST_DIR"
#endif

// Create a unique temporary directory. Writes the path into buf.
// Returns 0 on success, -1 on error.
int
test_tmpdir_create(char* buf, size_t cap);

// Recursively remove a directory tree (rm -rf equivalent).
int
test_tmpdir_remove(const char* path);

int
test_run_with_tmpdir(const char* command, const char* path);

// Create a single directory (no mode argument — ignored on Windows).
int
test_mkdir(const char* path);

// Check whether a file exists. Returns 1 if it exists, 0 otherwise.
int
test_file_exists(const char* path);

typedef struct test_thread test_thread;

// Start fn(arg) on a new thread. Returns 0 on success.
int
test_thread_start(test_thread** out, void (*fn)(void*), void* arg);

// Wait for the thread to finish and free resources. Returns 0 on success.
int
test_thread_join(test_thread* t);

// Poll until *flag is non-zero. Returns 0 once it is, -1 if timeout_ms elapsed
// first.
int
test_wait_flag(_Atomic int* flag, int timeout_ms);
