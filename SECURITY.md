# Security policy

ModelGate is a security tool, so a bug in it matters most when it makes a malicious file look clean.

## Reporting

Please report privately through GitHub: **Security tab > Report a vulnerability**. Do not open a
public issue for a bypass. Include the smallest input that reproduces it (a few bytes is ideal) and
the Python version. I will acknowledge within a few days and credit you if you want.

## What counts

- **A scanner bypass:** an input whose real unpickling would import something the policy treats as
  dangerous, but which ModelGate reports as `no-issues-found` or only `suspicious`.
- **A crash, hang or large memory use** when scanning a file (it should never raise, and should fail
  closed as `suspicious`).
- **A safe loader bypass:** `safe_loads` building a class that is not on the allow list.

## What does not

- Files reported `suspicious` because they use something not on the allow list. That is by design.
- `safe_loads` memory or time use. It restricts which classes load, not resources. Scan first and cap input size.
- Anything about formats ModelGate says it does not cover (see the README limitations).

## Please do not

Send live malware. Hand-assembled opcodes with a harmless payload (such as `echo`) are enough.

## Supported versions

Only the latest release on `main`.
