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

---

# Converter benchmark: `modelgate convert` vs `torch.load(weights_only=True)` + `save_file`

Run on ModelGate 0.5.1 plus the unreleased fixes that follow it (read-cap and speed), torch 2.16 (CPU), safetensors 0.8.0, Python 3.13, Windows, 4 CPUs.
Full tables: [`benchmark/CONVERT-RESULTS.md`](benchmark/CONVERT-RESULTS.md), raw data in
`benchmark/convert-results.json`, harness in `benchmark/convert_bench.py`
(`PYTHONPATH=. python benchmark/convert_bench.py`; needs torch, safetensors, psutil).

The comparison is with the route most people use to get to safetensors, not with the unsafe
`torch.load(weights_only=False)`. That loader runs whatever a checkpoint says, so the malicious files
were never given to it. Every payload is a harmless textbook one (`echo`, `1+1`, `pass`).

| | ModelGate | torch + save_file |
|---|---|---|
| Benign checkpoints converted bit-exactly (7: dtypes, views, shared weights, optimizer state...) | 7 | 7 |
| Malicious checkpoints refused with nothing written (8) | 8 | 8 |
| Malformed or crafted checkpoints: clean refusal (17) | 17 | 15 |
| Unclean outcomes (crash, timeout, killed, invalid output) | 0 | 0 |

**Where they differ**

- *Zero-stride "expand" tensor* (a 24-byte checkpoint declaring a 128-million-element view): torch
  materialises it, a 512 MB output and 712 MB of memory; ModelGate refuses.
- *40-dimension tensor*: torch converts it; ModelGate refuses anything over 16 dimensions. This is
  a limit of ModelGate, not a defence: no real model needs it.
- *Speed on large checkpoints, ModelGate is still a little slower*. 512 MB as 8 tensors: 12.3 s vs
  9.7 s. One 512 MB tensor: 14.8 s vs 14.0 s. Cost of the verified, atomic write: it hashes the source,
  checks every zip member, hashes what it writes and reads the output back once to compare. Before
  the optimisation pass (hash overlapped with disk I/O, one read-back instead of two, no slice copies)
  the same two cases took 16.4 s and 16.0 s. In a separate back-to-back comparison of the old and new
  code on the same files, the best of four runs improved by about 22% (8 tensors) and 40% (one tensor).
  This machine is noisy (the torch route itself ranged from 9.9 s to 14.0 s on the same file across
  runs), so treat differences under about 30% as unproven.
- *Memory on one huge tensor*: 552 MB for a single 512 MB tensor, down from 1048 MB (it no longer
  copies the slice), against 712 MB for torch; with 8 smaller tensors 280 MB against 712 MB.
- *Startup*: importing torch and safetensors costs about 6.8 s on this machine, ModelGate starts in
  0.7 s. That is why ModelGate wins on small files (64 MB: 2.8 s vs 7.6 s). It is startup, not
  conversion speed.

**Limits.** Seven benign checkpoints, all small except the speed cases; one machine, one run of 3
repeats; torch's CPU build; no evasion techniques in the hostile set; the unsafe baseline was
deliberately not run. Passing the hostile set shows the converter handles textbook payloads, not that
it is unbreakable.

**A bug the benchmark found.** Converting an empty or garbage file peaked at about 2 GB of memory
before refusing. `fh.read(max_bytes + 1)` allocates the whole size cap up front, even for a tiny file;
the same pattern was in `load` (512 MiB per call). Fixed by reading only the file's real size, with a
regression test. Released versions up to 0.5.1 contain it.
