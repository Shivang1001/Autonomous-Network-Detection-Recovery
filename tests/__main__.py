"""python -m tests : run every suite."""
from . import test_ceiling, test_dashboard, test_mininet_logic, test_multifault, test_openai_compat, test_pipeline, test_rl

failures = 0
for mod in (test_pipeline, test_mininet_logic, test_dashboard, test_openai_compat, test_rl, test_ceiling, test_multifault):
    names = [n for n in sorted(vars(mod)) if n.startswith("test_")]
    for n in names:
        try:
            getattr(mod, n)()
            print(f"PASS {mod.__name__.split('.')[-1]}::{n}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"FAIL {mod.__name__.split('.')[-1]}::{n}: {type(e).__name__}: {e}")
print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
raise SystemExit(1 if failures else 0)
