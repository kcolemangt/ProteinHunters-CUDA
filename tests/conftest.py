"""Imports that must happen before any test replaces a global.

`numpy.testing` is imported lazily by `np.testing.<anything>`, and on some
numpy versions importing it runs `check_support_sve()`, which calls
`subprocess.run`. A test that has monkeypatched `subprocess.run` and then
touches `np.testing` for the first time therefore feeds numpy's own probe into
its stub: the stub sees the string 'lscpu' instead of the command it expected,
and `command[0]` is the character 'l'.

Whether that happens depends on whether some earlier test already imported
numpy.testing, which makes it an order-dependent failure - seen on Python 3.9
with numpy 2.0.2 under two of twelve shuffle seeds, and not at all on 3.12 with
numpy 2.5.5, where the probe is gone. Importing it here, before collection,
removes the window for every test at once rather than one file at a time.
"""

import numpy.testing  # noqa: F401
