"""Test runner for the Python drills: every top-level test_* function, in file order.

    from drillcheck import run_tests, Skip
    ...
    if __name__ == "__main__":
        sys.exit(run_tests(globals(), "27_toposort"))

A failed assert prints its message; any other exception prints its type and the line it came
from. Raise Skip("why") in a test to skip it (a missing optional package).
The exit code is 0 when everything passed, 1 otherwise.
"""
import traceback


class Skip(Exception):
    pass


def run_tests(ns: dict, name: str) -> int:
    tests = [(k, v) for k, v in list(ns.items()) if k.startswith("test_") and callable(v)]
    fails = skips = 0
    for tname, fn in tests:
        try:
            fn()
        except Skip as e:
            skips += 1
            print(f"  skip {tname}: {e}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {tname}: {e}")
        except Exception as e:  # noqa: BLE001 - report anything a stub or a bug raises
            fails += 1
            where = traceback.extract_tb(e.__traceback__)[-1]
            print(f"  ERROR {tname}: {type(e).__name__}: {e}  (line {where.lineno}: {where.line})")
    n = len(tests) - skips
    if fails:
        print(f"{name}: {fails} of {n} tests FAILED")
    else:
        print(f"{name}: all {n} tests passed" + (f" ({skips} skipped)" if skips else ""))
    return 1 if fails else 0


def skipped(name: str, why: str) -> int:
    """For a drill whose packages are missing: prints the line verify.sh treats as a skip."""
    print(f"{name}: SKIPPED ({why})")
    return 0
