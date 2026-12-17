# ModelGate

A small, dependency-free **defensive** tool for ML model files that use Python's pickle format.

- **Scanner:** reads the pickle opcode stream and reports risky imports. It never unpickles anything.
- **Safe loader:** an allow-list `Unpickler` that refuses every global not explicitly permitted, so unknown tricks fail closed.
- **Differential fuzzer:** checks the scanner against CPython's real unpickler (see below).

Standard library only. Python 3.10+. Tested on 3.13 and 3.10. Version 0.4.0.

## Why

Pre-trained models are shared on model hubs, and loading a pickled model can run attacker code.
Hubs and tools use scanners to catch this, but recent research shows scanners can be evaded:
see *ShadowPickle: Evading Machine Learning Model Scanners via Stealthy Pickle Deserialization
Attacks* (Pradhan, Nambiar, Soremekun, [arXiv:2607.17503](https://arxiv.org/abs/2607.17503)).
That paper's recommendations point towards (a) scanners that follow how the Pickle VM resolves
imports rather than matching text, and (b) allow-listing instead of block-listing. ModelGate is a
small experiment with both ideas.

ModelGate is an independent project. It is not affiliated with the ShadowPickle authors and does
not reproduce their attacks or use their benchmark.

## Use

```
python -m modelgate scan model.pkl
python -m modelgate scan ./models --json
python -m modelgate scan ./models --fail-on unsafe --allow mypkg.layers:*
```

Exit codes: `0` nothing found, `1` suspicious, `2` unsafe, `3` usage error or nothing scanned.
`--fail-on unsafe` makes suspicious results exit 0. Directory scans pick up `.pkl .pickle .pt .pth
.bin .ckpt .npy .npz` (use `--all-files` for everything). PyTorch zips are opened and every member
that holds a pickle is scanned. Object-dtype `.npy` files are scanned; numeric ones contain no pickle.

```python
from modelgate import scan_bytes, scan_file, safe_loads
report = scan_bytes(open("model.pkl", "rb").read())
print(report.verdict)            # unsafe | suspicious | no-issues-found
obj = safe_loads(data)           # raises UnpicklingError on any non-allowed global
```

## Pre-load check: scan, then load the same bytes

```
modelgate load model.pkl                       # scan, then load through the allow-list loader
modelgate load model.pkl --expect-sha256 <hex> # refuse unless it is exactly the file you reviewed
```

```python
from modelgate import load_verified, LoadRefused
try:
    obj, report = load_verified("model.pkl", expect_sha256="...", max_bytes=200 * 2**20)
except LoadRefused as e:
    print(e, e.report)      # nothing was loaded
```

- The file is read **once**, into memory, with a size cap. Hashing, scanning and loading all use those
  same bytes, so the file cannot be swapped between the check and the load (there is a test for it).
- Loading uses the allow-list unpickler with the same allow list the scanner used, so even a scanner
  miss cannot build a class that is not on the list.
- `unsafe` is always refused. `suspicious` is refused unless you pass `--allow-suspicious` after
  reading the findings. A pickle that asks for an absurd memo table (which can stall or exhaust
  CPython's own loader) is flagged `memo-bomb` and refused.
- Plain pickle files only. PyTorch zips and `.npy` files are refused with advice: scan them, then load
  them with that library's own safe mode (`torch.load(..., weights_only=True)`,
  `numpy.load(..., allow_pickle=False)`). Exit codes: `0` loaded, `1` refused (suspicious), `2` refused (unsafe).
- It does not limit CPU time or memory while loading. For hostile input, load in a throw-away process or container.

## Policies, presets and SARIF

```
modelgate scan models/ --policy modelgate.json          # shared allow list for a team or repo
modelgate scan models/ --preset stdlib-data             # opt-in: datetime, decimal, fractions, Counter
modelgate scan models/ --sarif results.sarif            # also write SARIF 2.1.0
```

A policy file is JSON, and unknown keys are an error so a typo cannot silently weaken it:

```json
{"presets": ["stdlib-data"], "allow": ["mypkg.layers:*", "mypkg.model:Net"]}
```

- Policies and presets apply to `scan` and `load` alike, so the scan and the loader always agree.
- **The allow list never overrides the deny list.** `--allow os:system` still reports `os.system` as
  dangerous (tested). Presets hold only pure-data classes. Libraries such as scikit-learn or pandas are
  deliberately not presets: their classes can run code in `__setstate__`, so each is a decision for the
  model's owner.
- SARIF output is validated against the official 2.1.0 schema. Paths are relative, so an upload does
  not leak local directory names; names taken from files are escaped so they cannot inject markdown.
  To see findings in GitHub code scanning:

```yaml
- run: python -m modelgate scan models/ --sarif modelgate.sarif --fail-on unsafe
  continue-on-error: true
- uses: github/codeql-action/upload-sarif@v3     # pin to a commit SHA in real use
  with: { sarif_file: modelgate.sarif }
```

## How the scanner works

1. Walks opcodes with `pickletools.genops` and runs a **stack simulation** (MARK, memo, DUP,
   `STACK_GLOBAL`, `REDUCE`/`NEWOBJ`/`OBJ`/`INST`), so an import is recovered even when its module and
   name strings were memoised and fetched back later.
2. Reads `GLOBAL`/`INST` names from the raw bytes, the way the C unpickler does, not from pickletools'
   escape-decoded view. Applies the Python 2 to 3 name mapping only for protocol below 3, as CPython does.
3. Classifies each import: *dangerous* (os, subprocess, eval, nested loaders...), *suspicious*
   (indirection helpers such as `getattr`, or anything not on the allow list), or ok.
4. **If the stream cannot be parsed**, it does not stop and call it a day. The real C unpickler can
   read some things pickletools rejects (found by the fuzzer, see `AUDIT.md`), so the bytes that follow
   are probed for imports and risky names. A hit gives `unsafe`.
5. Hostile-input hardening: reads are capped to the bytes that remain, lines to 1 MiB, zip members
   to 1 GiB; nesting does not recurse; the scanner never raises; control characters in names are
   escaped in terminal output.
6. The verdict is never "safe". It is `no-issues-found`, meaning nothing matched the policy.

## How it was checked

See [AUDIT.md](AUDIT.md) for the full list of bugs found and fixed.

- **99 unit tests**, passing on Python 3.13 and 3.10.
- **Differential fuzzing** (`python tools/diff_fuzz.py 12000 SEED`): CPython's real `Unpickler` runs with
  `find_class` stubbed, so nothing executes. Every risky import it requests must be reported by the
  scanner, and every dangerous one must give an `unsafe` verdict. A 1,500-case run is part of the tests.
  The results on the final code are recorded in AUDIT.md.
- A small [benchmark against picklescan, fickling and ModelScan](BENCHMARK.md) on 97 harmless files,
  with its limits stated up front (self-made corpus, basic cases only, no evasion techniques).
- Hostile-input probes, and numpy 2.5 array pickles (protocols 2 to 5) with no false positives.

Throughput on a quiet machine, memory-mapped: about 1.6 MB/s (0.18 M opcodes/s) on opcode-dense
pickles, which is slow because `pickletools` is pure Python. Zip checkpoints are fast because tensor
data is never parsed (a 200 MB archive scans in about 1.3 s).

## Limitations (please read)

- **Not evaluated against ShadowPickle or PickleBench.** I have not run it on the paper's attack
  samples, so I make no claim about how it fares against them.
- Passing my own differential fuzzer found real bugs but is not a proof. The generators are mine.
- The probe after a parse failure is heuristic (regex plus a name list), not a second full parser.
- The allow list covers common PyTorch and NumPy checkpoints only. Other models will show
  "suspicious" until you extend `policy.py` or pass `--allow`.
- **`safe_loads` limits which classes can be built, not memory or time.** A 35-byte pickle can make
  CPython's own loader stall for minutes allocating a memo table. Scan first and cap input size.
- Scan and hash read the file separately. Load exactly the file you scanned and compare sha256.
- Not covered: compressed pickles, joblib compression, Keras HDF5 lambdas, ONNX custom ops.
- Static scanning cannot prove a file is safe. For untrusted models prefer safetensors.

## Next steps

- Re-run the benchmark on a real corpus of Hugging Face checkpoints and with evasion samples from published research.
- Measure false positives on a sample of real Hugging Face checkpoints.
- Run the CI workflow on GitHub (written, never run).

## Licence

MIT
