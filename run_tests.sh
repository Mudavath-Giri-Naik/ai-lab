#!/bin/sh
# Run each day's tests in its own process (days share module/test names).
rc=0
for d in day*/; do
  ls "$d"test_*.py >/dev/null 2>&1 || continue
  (cd "$d" && uv run --project .. pytest -q -p no:cacheprovider) || [ $? -eq 5 ] || rc=1
done
# Tests rewrite timestamped output files; during a commit restore them so pre-commit does not see changes.
f=$(git diff --name-only); [ -n "$PRE_COMMIT" ] && [ -n "$f" ] && git checkout -- $f
exit $rc
