#include "test_platform.h"
#include "util/prelude.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int
check_directories(const char* parent)
{
  char first[256] = { 0 }, second[256] = { 0 };
  CHECK(Fail, test_tmpdir_create(first, sizeof(first)) == 0);
  CHECK(Fail, test_tmpdir_create(second, sizeof(second)) == 0);
  CHECK(Fail, strcmp(first, second) != 0);
  const char* slash = strrchr(first, '/');
  CHECK(Fail, slash && (size_t)(slash - first) == strlen(parent));
  CHECK(Fail, strncmp(first, parent, strlen(parent)) == 0);
  CHECK(Fail, test_file_exists(first));
  CHECK(Fail, test_tmpdir_remove(first) == 0);
  CHECK(Fail, !test_file_exists(first));
  CHECK(Fail, rmdir(second) == 0);
  return 0;

Fail:
  rmdir(first);
  rmdir(second);
  return 1;
}

int
main(void)
{
  char parent[] = "O'Brien $HOME XXXXXX";
  char short_path[sizeof(parent)] = { 0 };
  CHECK(Fail, unsetenv("TMPDIR") == 0);
  CHECK(Fail, check_directories("/tmp") == 0);
  CHECK(Fail, setenv("TMPDIR", "", 1) == 0);
  CHECK(Fail, check_directories("/tmp") == 0);
  CHECK(Fail, mkdtemp(parent));
  CHECK(Cleanup, setenv("TMPDIR", parent, 1) == 0);
  CHECK(Cleanup, check_directories(parent) == 0);
  CHECK(Cleanup, test_tmpdir_create(short_path, sizeof(short_path)) == -1);
  CHECK(Cleanup, short_path[0] == '\0');
  CHECK(Cleanup, rmdir(parent) == 0);
  return 0;

Cleanup:
  rmdir(parent);
Fail:
  return 1;
}
