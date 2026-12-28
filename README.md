# ModelGate

A small, dependency-free **defensive** tool for ML model files that use Python's pickle format.

- **Scanner:** reads the pickle opcode stream and reports risky imports. It never unpickles anything.
- **Safe loader:** an allow-list `Unpickler` that refuses every global not explicitly permitted, so unknown tricks fail closed.
- **Differential fuzzer:** checks the scanner against CPython's real unpickler (see below).

Standard library only. Python 3.10+. Tested on 3.13 and 3.10. Version 0.12.0.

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

The other commands, covered in their own sections below:

```
python -m modelgate load model.pkl                              # scan, then load the same bytes
python -m modelgate convert model.pt -o model.safetensors       # PyTorch checkpoint to safetensors, no pickle run
python -m modelgate imports model.pt                            # what it imports, to help build an allow list
```

Exit codes for `scan`: `0` nothing found, `1` suspicious, `2` unsafe, `3` usage error or nothing scanned.
`--fail-on unsafe` makes suspicious results exit 0. Directory scans pick up `.pkl .pickle .pt .pth
.bin .ckpt .npy .npz` (use `--all-files` for everything). PyTorch zips are opened and every member
that holds a pickle is scanned. Object-dtype `.npy` files are scanned; numeric ones contain no pickle.

```python
from modelgate import scan_bytes, scan_file, safe_loads
report = scan_bytes(open("model.pkl", "rb").read())
print(report.verdict)            # unsafe | suspicious | no-issues-found
obj = safe_loads(data)           # raises UnpicklingError on any non-allowed global
```

### Scan a Hugging Face model by name

```
modelgate scan hf:org/model
modelgate scan hf:org/model@<branch, tag or commit>
```

The revision is resolved to a commit, then each pickle-bearing file (the same extensions as a folder
scan; `--all-files` for everything) is downloaded to a temporary folder, scanned and deleted. Results are
named `hf:org/model@<commit>/<file>`, so you can load exactly that commit afterwards. Downloads stop at
2048 MiB per repository (`--max-size` changes it). A file that is skipped or cannot be fetched in full is
reported `suspicious` (`not-scanned`), never clean. Public repositories only; no token is read or sent.
This is the one command that uses the network.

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
- Plain pickle files only. PyTorch zips and `.npy` files are refused by `load`; to use a PyTorch
  checkpoint without ever running its pickle, convert it (next section). Exit codes: `0` loaded, `1` refused (suspicious), `2` refused (unsafe).
- By default it does not limit CPU time or memory while loading. Add `--sandbox` for that (next section).

### Resource-limited loading

```
modelgate load model.pkl --sandbox                       # 1024 MiB, 30 s CPU, 60 s wall clock
modelgate load model.pkl --limit-memory 512 --limit-cpu 10 --limit-time 20
modelgate convert weights.pkl -o weights.safetensors --sandbox   # plain pickles only
```

The pickle is unpickled in a separate Python process that has hard limits, so a huge or hostile
file can only take down that process. The child runs with `-I`, an empty working folder and a scrubbed
environment (no tokens, no `PYTHON*` variables). It uses the same allow list, pickles the result
again and sends it back; the parent scans those bytes and loads them with the allow-list unpickler,
so the parent never reads bytes the original file controls. Python API:
`load_verified(path, limits=Limits(memory_mb=512))`.

- Memory and CPU limits are set by the child on itself (Linux, macOS) or by a Windows job object. The
  wall-clock limit is enforced by the parent, which kills the child and anything it started.
- Windows and Linux enforce the memory limit. macOS ignores `RLIMIT_AS`, so there only the CPU and
  wall-clock limits apply.
- While the child loads, it may not write files, read outside Python's import folders, use the network,
  start processes or load native libraries. An attempt refuses the file, even if the code catches the
  error. This guards against an allow-listed class misusing the arguments a hostile file gives it.
  Importing an allow-listed module is not restricted.
- The blocking is a Python audit hook, **not an operating-system sandbox**: native code that calls the
  OS directly gets past it.
- The result must survive a second pickling: unusual objects that load in-process can be refused here.
- The memory limit was exercised on Windows. The Linux code path (`setrlimit`) is exercised by CI only.

## Convert to safetensors

```
modelgate convert model.pt -o model.safetensors
```

[safetensors](https://github.com/huggingface/safetensors) cannot hold code, so converting a checkpoint
removes the pickle risk for good. Most converters run `torch.load` first, which is the dangerous step.
This one never imports torch and never runs anything from the file:

1. It reads the PyTorch zip, scans the exact `data.pkl` bytes with the ModelGate scanner and refuses
   `unsafe` (exit 2).
2. It parses those same bytes with an unpickler that knows only a short fixed list of names (the tensor
   rebuild helpers and storage types) and swaps them for inert stand-ins that just record shape,
   stride, offset and dtype. Any other global is refused, even if you widened the allow list.
3. It checks every number (non-negative sizes, a tensor must stay inside its storage, storage sizes
   must match what the pickle declared), reads the raw storage bytes, and writes the file.
4. The output is written to a temporary file, read back, checked against checksums taken while writing,
   and only then moved into place. A failure leaves nothing behind and never touches an existing file.

The header records `converted_by` and the sha256 of the source, so you can trace a `.safetensors`
file back to the checkpoint it came from. Output is validated against the format rules
(contiguous offsets, sizes that match shape and dtype) and is read back by the official library in the tests.

| Option | Meaning |
|---|---|
| `-o FILE` | the file to write (required; refuses to overwrite without `--force`) |
| `--key NAME` | take the tensors from this entry of the checkpoint (otherwise `state_dict` / `model_state_dict` / `model` is picked automatically) |
| `--metadata K=V` | add a string entry to the header (repeatable) |
| `--max-size MIB` | refuse checkpoints with more tensor data than this (default 8192) |
| `--json` | machine-readable result |

Also converts a plain pickle holding a dict of NumPy arrays (needs numpy; loaded through the allow-list
loader). Non-tensor entries (epoch counters, optimizer state) are skipped and listed. Exit codes match
`load`: `0` converted, `1` refused, `2` refused as unsafe, `3` usage error. Python API:
`modelgate.convert(src, dst)`.

### Whole model folders and shards

```
modelgate convert ./my-model -o ./my-model-safetensors
```

Pass a folder holding `pytorch_model.bin`, or the sharded layout (`pytorch_model.bin.index.json` plus
`pytorch_model-0000N-of-0000M.bin` files). The output folder gets `model.safetensors`, or
`model-0000N-of-0000M.safetensors` with a matching `model.safetensors.index.json`, plus
`modelgate-manifest.json` with the sha256 of every source and output file.

- The index is untrusted input too. It is size-capped and checked strictly: shard names must be plain
  file names that exist in the folder (no paths, no `..`), and each shard must hold exactly the tensors
  the index says it holds. Anything else is refused.
- Every shard is scanned and parsed the same way as a single file. One unsafe shard refuses the whole folder.
- All shards are converted into a temporary folder next to the output and moved into place only after
  every one has been checked. A refused or failed run leaves no output and no leftovers.
- Memory stays at about one tensor's storage, not a whole shard. The output folder must be new or empty
  unless you pass `--force`, which replaces files with the same names and keeps the rest.
- Symlinked shards (as in the Hugging Face cache) are followed.
- `--max-size` applies per shard; `--key` does not apply to folders.

Old-format (pre-zip, `_use_new_zipfile_serialization=False`) checkpoints convert too: each of their five
header pickles is scanned and parsed on its own, and a storage-length mismatch or trailing data is refused.

Limits: very old tar-format `.pt` files, old-format storage views and big-endian checkpoints are refused; complex dtypes and
quantised tensor types are not supported; tied or shared weights are written as separate copies.
A `memo-bomb` finding is always refused, even with `--allow-suspicious`.

Converting a folder also copies the files a model needs to be usable: `config.json`,
`generation_config.json`, the processor configs and the tokenizer files (a fixed list of data files).
Nothing else is copied, so no `.py` files and no pickles. `.json` files must parse, and a symlink is followed
only inside the model folder or the Hugging Face cache. Anything left out is printed, and if the config
names custom code (`auto_map`) you are told, because that code is not copied or checked.

## Build an allow list: see what a file imports

```
modelgate imports model.pt                  # every import, marked allowed, review or never
modelgate imports model.pt -o draft.json    # also write a draft policy file
```

`review` means a person could add the name to the allow list. `never` means it is dangerous, or something
the allow list cannot or should not approve (indirection helpers such as `getattr`, dotted attribute paths,
`*`, names that are not plain ASCII identifiers). **The draft approves nothing.** It lists the names under
`"review"`, which `--policy` rejects. Move the names you trust into `"allow"`, delete `"review"`, then pass
the file with `--policy`. Importing a name runs its module's code, so allow only modules you know.

No draft is written for an `unsafe` file. Lines marked `ALSO` are other scan findings, which an allow list
does not clear. Takes local files and folders, not `hf:` names. Exit codes: `0` nothing to review,
`1` something to review or look at, `2` unsafe, `3` usage error.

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
- uses: github/codeql-action/upload-sarif@536ab0cf61cdc964bbc218ac93b5274e7c297b2c  # v4.39.7
  with: { sarif_file: modelgate.sarif }
```

## In CI and in pre-commit

Both ship in this repository and need a tag that contains them (v0.8.0 is the first), or a commit SHA.

**GitHub Action.** Scans the paths you give it, fails the job on the verdict you choose, and writes SARIF:

```yaml
permissions:
  contents: read
  security-events: write          # only for the SARIF upload below
steps:
  - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
  - id: modelgate
    uses: cutewizzy11/ModelGate@v0.12.0      # better: the full commit SHA of that tag
    with:
      path: models/                 # files or folders, space separated (default ".")
      fail-on: unsafe               # or "suspicious" (default)
      # allow: "mypkg.layers:*"     # extra allowed globals
      # policy: modelgate.json      # shared policy file
      # all-files: "true"           # not only known model extensions
  - if: always() && steps.modelgate.outputs.sarif-file != ''
    uses: github/codeql-action/upload-sarif@536ab0cf61cdc964bbc218ac93b5274e7c297b2c  # v4.39.7
    with: { sarif_file: "${{ steps.modelgate.outputs.sarif-file }}" }
```

The action installs ModelGate from its own checkout, so the version you pin is the version that runs
(nothing is fetched from PyPI). Inputs reach the script through environment variables, never shell
text, and a value that starts with `-` or a SARIF path outside the workspace is refused. Outputs:
`exit-code` (`0` clean, `1` suspicious, `2` unsafe) and `sarif-file`. A folder with no model files is a
notice, not a failure. The verdict also goes to the job summary.

**pre-commit hook.** Scans the model and pickle files in each commit:

```yaml
repos:
  - repo: https://github.com/cutewizzy11/ModelGate
    rev: v0.12.0
    hooks:
      - id: modelgate-scan
        # args: [--fail-on, unsafe, --allow, "mypkg.layers:*"]
```

It matches `.pkl .pickle .pt .pth .bin .ckpt .npy .npz`. Because `.bin` is also used for safe formats,
the scanner reports a strictly valid safetensors file as `info: safetensors` (not a finding), and a Git
LFS pointer as `info: git-lfs-pointer` (fetch the real file and scan that). Anything else that is not a
parseable pickle is still `suspicious`, and a file holding a dangerous pickle is still `unsafe`.

## How the pieces fit

```mermaid
flowchart TD
    user([User]) --> cli["CLI: __main__.py<br/>scan / load / convert / imports"]

    subgraph scanning [Policy and scanning]
        policy["policy.py<br/>allow list, deny list, presets"]
        scanner["scanner.py<br/>opcode stack simulation"]
        policy -- classifies globals --> scanner
    end

    subgraph loading [Verified loading]
        verified["verified.py<br/>scan, hash, load the same bytes"]
        safeload["safeload.py<br/>allow-list unpickler"]
        verified -- loads same bytes --> safeload
    end

    subgraph converting [Conversion to safetensors]
        convert["convert.py"]
        torchzip["torchzip.py<br/>reads PyTorch zips, never imports torch"]
        st["safetensors_io.py<br/>validated, atomic writer"]
        convert --> torchzip
        convert --> st
    end

    subgraph reports [Report output]
        sarif["sarif.py"]
        text["terminal or JSON report"]
    end

    cli -- builds policy --> policy
    cli -- scans paths --> scanner
    cli -- requests load --> verified
    cli -- requests convert --> convert
    cli --> sarif
    cli --> text

    verified -- scans same bytes --> scanner
    policy -- limits globals --> safeload
    torchzip -- scans data.pkl --> scanner
    sarif -- emits SARIF --> viewer([SARIF viewer])
    st -- writes --> out[(model.safetensors)]
```

`load` and `convert` both scan first and refuse `unsafe`. `load` then unpickles the same bytes through
the allow list; `convert` never unpickles with real classes at all, it only records tensor shapes
and copies the raw bytes.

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

- **255 unit tests** (plus real-torch interop tests), passing on Python 3.13 and 3.10.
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
  CPython's own loader stall for minutes allocating a memo table. Scan first and cap input size, or
  load with `--sandbox`, which adds memory, CPU and wall-clock limits and blocks file and network access
  in a child process.
- Scan and hash read the file separately. Load exactly the file you scanned and compare sha256.
- Not covered: compressed pickles, joblib compression, Keras HDF5 lambdas, ONNX custom ops.
- Static scanning cannot prove a file is safe. For untrusted models prefer safetensors.

## Next steps

- Re-run the benchmark on a real corpus of Hugging Face checkpoints and with evasion samples from published research.
- Measure false positives on a sample of real Hugging Face checkpoints.

## Licence

MIT
