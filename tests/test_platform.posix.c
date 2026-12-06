#include "test_platform.h"

#include "platform/platform_io.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int
test_tmpdir_create(char* buf, size_t cap)
{
  const char* parent = getenv("TMPDIR");
  if (!parent || !*parent)
    parent = "/tmp";
  const char* slash = parent[strlen(parent) - 1] == '/' ? "" : "/";
  int len = snprintf(buf, cap, "%s%stest_XXXXXX", parent, slash);
  if (len >= 0 && (size_t)len < cap && mkdtemp(buf))
    return 0;
  if (cap)
    buf[0] = '\0';
  return -1;
}

int
test_tmpdir_remove(const char* path)
{
  return platform_remove_tree(path);
}

int
test_mkdir(const char* path)
{
  if (mkdir(path, 0755) != 0 && errno != EEXIST)
    return -1;
  return 0;
}

int
test_file_exists(const char* path)
{
  struct stat st;
  return stat(path, &st) == 0;
}

struct test_thread
{
  pthread_t handle;
  void (*fn)(void*);
  void* arg;
};

static void*
thread_trampoline(void* p)
{
  struct test_thread* t = (struct test_thread*)p;
  t->fn(t->arg);
  return NULL;
}

int
test_thread_start(struct test_thread** out, void (*fn)(void*), void* arg)
{
  struct test_thread* t = (struct test_thread*)malloc(sizeof(*t));
  if (!t)
    return -1;
  t->fn = fn;
  t->arg = arg;
  if (pthread_create(&t->handle, NULL, thread_trampoline, t) != 0) {
    free(t);
    return -1;
  }
  *out = t;
  return 0;
}

int
test_thread_join(struct test_thread* t)
{
  if (!t)
    return -1;
  int rc = pthread_join(t->handle, NULL);
  free(t);
  return rc == 0 ? 0 : -1;
}
