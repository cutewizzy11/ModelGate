# Benchmark: ModelGate vs picklescan, fickling and ModelScan

**Read the limits section before quoting any number.** This is a small, self-made benchmark of
basic cases, not evidence about resistance to a determined attacker.

## What was run

97 files, all harmless and all only *scanned*, never loaded (`benchmark/build_corpus.py` builds them):

| group | files | what it is |
|---|---|---|
| malicious, direct | 64 | textbook `__reduce__` payloads (`os.system`, `subprocess.*`, `eval`, `exec`, `open`, `__import__`, ...) with no-op arguments such as `echo`, at pickle protocols 0, 2, 4, 5 |
| malicious, in a model | 3 | a normal-looking state dict with one payload object inside |
| malicious, in a container | 5 | PyTorch-style zips, and an object-dtype `.npy` |
| benign | 17 | plain data at protocols 0-5, numpy arrays, a torch-style state dict, plus two files using stdlib or user classes |
| malformed | 7 | truncated, garbage, empty, 2 MiB line, absurd declared length, 50,000-deep nesting, memo bomb |
| speed | 1 | one 14 MB ordinary pickle |

Each tool was run as its own command-line program, one file at a time, with stdin closed and a
timeout, the way a CI job would run it. Exit code 0 is "clean" and 1 is "flagged" (ModelGate: 1 or
2). A traceback or any other exit code is an "error".

Versions: ModelGate 0.4.0, picklescan 1.0.4, fickling 0.1.12, ModelScan 0.8.8 on Python 3.10
(ModelScan does not support 3.13, and 3.10 gets the older fickling and picklescan). A second run on
Python 3.13 with the newest picklescan 1.0.5 and fickling 0.1.13 is in
[benchmark/RESULTS-py313.md](benchmark/RESULTS-py313.md). The conclusions did not change, with one difference: picklescan scored 0/1 on the `.npy` file there,
probably because numpy was not installed in that environment.
Full tables, with every miss and false alarm listed by file: [benchmark/RESULTS.md](benchmark/RESULTS.md).
Raw output: `benchmark/results.json`.

## Results (Python 3.10 run)

| | files | ModelGate | picklescan | fickling | ModelScan |
|---|---|---|---|---|---|
| malicious files flagged | 72 | **72** | 56 | 68 | 47 |
| benign files flagged (false alarms) | 17 | 2 | 0 | 11 (plus 3 errors) | 0 |
| malformed files that crashed or timed out the tool | 7 | 0 | 1 | 3 | 5 |

## What the numbers do and do not say

**Where the others missed (default settings):**
- **picklescan** did not flag `builtins.open`, `builtins.__import__`, `importlib.import_module`,
  `torch.load` or `pandas.read_pickle` (16 files). Those are not on its default list.
- **ModelScan** missed `subprocess.call/Popen/check_output` in protocol 0 and 2 files (9 files with
  the zips). For protocol 2 and below, `pickle.dumps` writes the Python 2 name `commands.call`
  instead of `subprocess.call`, and ModelScan did not flag `commands`. It also did not flag `open`,
  `importlib`, `ctypes`, `torch.load`, `pandas.read_pickle` or `commands.getoutput`. Protocol 2 is
  still what older PyTorch checkpoints use, so this is a realistic shape.
- **fickling** flagged every payload that it could open. The 4 it "missed" are zip files: its
  `--check-safety` command reported "No pickle files detected" for a `.pt` archive. It has an
  archive API that I did not use.

**Where ModelGate is worse or merely different:**
- **It flags more benign files by design.** It is default-deny: anything not on its allow list is
  "suspicious". That is why it flagged `datetime`/`decimal` data and a user-defined class
  (2 of 17). With `--preset stdlib-data` the first is clean. picklescan and ModelScan flagged
  neither, because they only look for known-bad names. The price of that is the misses above.
- **fickling flagged 11 of 17 benign files and errored on 3 more.** It is stricter still: it flags `set()` calls and any
  non-stdlib import such as numpy, even at its default settings. That is a design choice, not a bug,
  but it matters if you want to scan many models.
- **Speed is not a win.** On one 14 MB file ModelGate, picklescan and ModelScan are the same order
  of magnitude (a few seconds to ten, noisy on a shared machine, process start-up included) and
  fickling is roughly 5 to 7 times slower. All are pure Python.
- **ModelGate scans PyTorch zips and `.npy` files itself, but has no torch-aware loader.** Its
  `modelgate load` command refuses those formats and points you to each library's own safe mode.

## Limits (please read)

1. **I wrote the corpus and I wrote ModelGate.** My choice of "dangerous callables" overlaps with
   ModelGate's own deny list (`open`, `__import__`, `torch.load` and others), so ModelGate matching
   them is partly circular. Its default-deny rule would also flag nearly any unknown import, so
   "flagged" is not the same as "understood".
2. **There are no evasion techniques in this corpus.** I did not build samples designed to slip past
   other scanners, including the techniques in the ShadowPickle paper, and I have not run
   PickleBench. These numbers say nothing about how any tool fares against a determined attacker.
3. **Small and synthetic.** 97 files, no real Hugging Face models, no real PyTorch checkpoints (torch
   was not installed). A real corpus would change the false-alarm numbers most.
4. **Default settings only.** All three other tools can be configured. ModelScan in particular lets
   you add names to its deny list, so its misses are partly a configuration matter.
5. **Windows, single machine.** `os.system` pickles as `nt.system` there. Timings are noisy.
6. **Versions matter.** These are the versions available on Python 3.10 at the time; newer releases
   may differ (the 3.13 run for picklescan and fickling did not change the conclusions).

## Reproduce

```
python -m venv bench && bench/bin/pip install picklescan fickling modelscan numpy   # Python 3.10-3.12
bench/bin/python benchmark/build_corpus.py benchmark/corpus
bench/bin/python benchmark/run_bench.py --bindir bench/bin
```

`tests/test_benchmark_corpus.py` checks that ModelGate flags every malicious sample, passes the plain
benign ones and never crashes on the malformed ones, so the ModelGate column cannot silently drift.
