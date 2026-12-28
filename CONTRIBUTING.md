# Contributing to ModelGate

Bug reports, false positives and pull requests are welcome.

**Found a way to make a dangerous file look clean?** Do not open a public issue or pull request.
Follow [SECURITY.md](SECURITY.md).

## Set up

ModelGate uses only the standard library and supports Python 3.10+.

```
git clone https://github.com/cutewizzy11/ModelGate.git
cd ModelGate
python -m unittest discover -s tests
```

Some tests are skipped unless numpy, torch or safetensors are installed.

## Rules for changes

- Add a test that fails without your change.
- No new runtime dependencies.
- Fail closed: anything that cannot be parsed or resolved is reported, never ignored.
- Never call a file "safe". The best verdict is `no-issues-found`.
- Test files use harmless payloads only (such as `echo`), built from opcodes. Never commit live malware,
  and never load a test payload with `pickle.load` or `torch.load`.
- A change to scanner stack handling should also pass `python tools/diff_fuzz.py 12000 1`.
- Every new finding kind needs a rule in `modelgate/sarif.py`.

## Pull requests

Keep each one to a single change, and update the README or AUDIT.md if behaviour changes.
By contributing you agree that your work is licensed under the [MIT licence](LICENSE) and that you
follow the [code of conduct](CODE_OF_CONDUCT.md).
