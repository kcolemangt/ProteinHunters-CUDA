"""Timeouts for tests that are not about timing.

A test that asserts a worker SUCCEEDS must not also assert that it was quick.
These suites start real subprocesses, and a Python interpreter that starts in
30 ms on an idle machine takes ten times that under load, so a budget chosen to
look tidy becomes a failure that depends on what else the machine is doing.

PATIENT is for those: large enough that exceeding it means something is wrong
rather than busy. Only a test whose assertion IS the timeout should use a short
one, and it should keep the short clock on the step being tested rather than on
process startup.
"""

PATIENT = 60
