# Audit log

What was checked on ModelGate 0.1 -> 0.2, what was found, and what was done about it.
Everything listed under "Found" was reproduced by a test or script before it was fixed.

## How it was checked

1. **Differential fuzzing against the real unpickler** (`tools/diff_fuzz.py`). CPython's own
   C `Unpickler` is run with `find_class()` replaced by a stub that records the `(module, name)`
   it is asked for and returns a harmless class, so nothing real is ever imported or called.
   Invariants, per input:
   * every risky import the real loader requests must be reported by the scanner by name, or
     covered by a conservative finding (`parse-error`, `dynamic-import`, `extension-ref`);
   * stricter: every *dangerous* import the real loader requests must give an `unsafe` verdict.
   Inputs come from three generators: random opcode programs biased towards memo/stack tricks,
   byte-level mutations of real pickles, and text-opcode "quirk" prefixes followed by a payload.
2. **Unit tests** (`tests/`, 56 tests): every finding below has a regression test.
3. **Hostile-input probes**: declared lengths up to 8 EiB, 2 MiB lines, 50 000-deep nesting,
   memo-index bombs, garbage, corrupt and duplicate-name zips, ANSI escape sequences in names.
4. **Real-library check**: numpy 2.5 array pickles (protocols 2-5) and `.npy` object arrays.
5. **Two interpreters**: Python 3.13 and 3.10.

## Final results (final code)

| Check | Result |
|-------|--------|
| Unit tests, Python 3.13 | 56 passed |
| Unit tests, Python 3.10 | 56 passed (numpy-dependent tests skipped where numpy is absent) |
| Differential fuzz, 3.13, seeds 31, 32, 33 (12,000 cases each) | 0 missed, 0 weak verdicts |
| Differential fuzz, 3.10, seed 34 (12,000 cases) | 0 missed, 0 weak verdicts |
| Risky imports the real loader requested, across those 48,000 cases | 12,797, every one reported (about 85% by exact name, the rest by a conservative finding) |
| Dangerous imports among them | 7,678, every one gave an `unsafe` verdict |
| Throughput | about 1.6 MB/s on opcode-dense pickles; a 200 MB zip checkpoint in about 1.3 s |

## Found and fixed

| # | Problem | How it was found | Fix |
|---|---------|------------------|-----|
| 1 | **Parser differential (most important).** CPython's C unpickler reads the text integer `I3\x00\n` as 3; `pickletools` rejects it. The scanner stopped at that opcode and never saw a malicious import placed after it, while the real loader went on to import `posix.system`. Reported only as a generic "suspicious". | Fuzzer: a case that loaded but would not parse | On any parse failure the scanner now probes the unparsed bytes for imports and for risky names in the exact encodings pickle uses; result is `unsafe`. Verified that the real unpickler does reach the import in the test sample. |
| 2 | Module names containing a space were split in the wrong place (`colle tions` shown as `colle.tions`). | Fuzzer | `GLOBAL`/`INST` names are now re-read from the raw bytes. |
| 3 | `pickletools` applies backslash escapes to `GLOBAL` text; the real unpickler does not, so the two could disagree about the name. | Code review of pickletools | Same raw-byte re-read. |
| 4 | `DUP` was not tracked, losing the value of a duplicated string. | Code review, then test | Stack simulation duplicates the top. |
| 5 | `OBJ` calls were not marked as called. | Code review | Fixed. |
| 6 | Python 2 aliases (`__builtin__`, `copy_reg`, `commands` ...) were only partly handled, and always applied. CPython maps them only for protocols below 3. | Fuzzer + reading CPython behaviour | Uses CPython's own `_compat_pickle` tables, and only below protocol 3. |
| 7 | **False positive on real data:** numpy protocol-5 array pickles import `numpy._core.numeric._frombuffer`, which was not on the allow list. | Test with real numpy | Added to the allow list. |
| 8 | If the first pickle failed to parse, scanning carried on from the middle of the file, giving noise and wasting time. | Hostile-input probe | Stops at the first failure. |
| 9 | **Memory DoS in the scanner.** A pickle declaring a 3 GiB string could make a buffered file allocate that much before noticing the file was short. | Hostile-input probe | Reads are capped to the bytes that remain, and single lines to 1 MiB. Peak memory on those inputs is about 1 MB. |
| 10 | Terminal injection: a hostile module name containing ANSI escapes could clear or forge the scanner's own output. | Test | Control characters are escaped in text output. |
| 11 | Scanner could raise on unreadable, corrupt or encrypted input. | Test | Never raises: errors become `io-error` findings (suspicious). |
| 12 | Zip handling: only the first of duplicate-named members would be trusted; oversized members read whole; pickles without a `.pkl` name ignored silently. | Review | All members scanned; 1 GiB cap with a `too-large` finding; look-alikes reported as info. |
| 13 | Compressed containers (gzip/bzip2/xz/zstd) were parsed as garbage. | Review | Reported as `compressed-container` (suspicious) rather than silently passed or mislabelled. |
| 14 | An empty directory scan exited 0 ("all clear"). | CLI test | Exit code 3. |
| 15 | Dotted attribute paths (`OrderedDict.__init__.__globals__`) were not examined. | Review | Classified as dangerous/suspicious. |
| 16 | A junk entry (`builtins_eval`) in the deny list; deny list too small. | Review | Removed; expanded with well-known gadget modules. |
| 17 | Slow on large files (0.04 M opcodes/s): `pickletools` makes a `tell()` system call per opcode on real files. | Benchmark | Memory-mapped input; 4.3x faster. |

## 0.3.0 additions

* `modelgate load` / `load_verified`: scan, hash and load the same in-memory bytes (swap-after-scan test),
  allow-list loader with the scanner's allow list, size cap, sha256 pinning, container refusal.
* New scanner finding `memo-bomb` (memo index over 16 million): closes the loader stall found earlier
  for the verified-load path. 76 tests pass on 3.13 and 3.10; fuzz seeds 41 and 42 (10,000 cases each): 0 missed.

## 0.4.0 additions

* `--policy` JSON files and opt-in `--preset stdlib-data`; the allow list can never override the deny list.
* `--sarif`: output checked against the official SARIF 2.1.0 schema (0 errors). Bug found by its own tests:
  fingerprints ignored the file path, so identical findings in two files collided. Fixed.
* 95 tests pass on 3.13 and 3.10.

## Benchmark

`BENCHMARK.md`: 97 harmless files vs picklescan, fickling and ModelScan. ModelGate flagged 72/72 textbook
payloads (others 47 to 68) but flagged 2/17 benign files (default-deny). Self-made corpus, no evasion
techniques, so it is not a claim about ShadowPickle or PickleBench. 99 tests pass.

## Found, not a scanner bug (worth knowing)

* **The loader itself is a DoS target.** A 35-byte input (`LONG_BINPUT` with index ~1.4 billion)
  made CPython's real unpickler stall for 167 s allocating a memo table. The scanner is unaffected
  (sparse dict). `safe_loads` restricts *which classes* can be built; it does **not** bound memory.
  Scan first, and cap input size, before loading anything untrusted.

## Behaviour that is a deliberate decision

* A stream that cannot be parsed **and** carries a risky name (`os`, `posix`, `eval` ...) in a pickle
  string encoding is reported `unsafe`, not just `suspicious`. A genuine model file parses cleanly,
  so this can only wrongly flag a *corrupt* file that happens to contain such a string.
* The best verdict is `no-issues-found`, never "safe".

## 0.5.0 additions: the safetensors converter

* `modelgate convert` (modules `convert`, `torchzip`, `safetensors_io`) reads PyTorch zip checkpoints
  without importing torch or running pickle code, and writes safetensors.
* **Bug found by the new mutation fuzz, fixed:** `--allow-suspicious` let a `memo-bomb` finding through
  to CPython's loader, which stalled for about 240 s on a 100-byte input (one case in 400 mutated
  checkpoints). The same hole existed in `load --allow-suspicious` since 0.3.0. A memo-bomb is now
  a hard refusal that no flag overrides, in both paths, with regression tests.
* Checked: 30 tests with real torch 2.16 and the official safetensors loader (dtypes, scalars, empty,
  transposed and strided views, nested state dicts, a real malicious `torch.save` file); 400-case
  mutation fuzz of `data.pkl`, where the only allowed outcomes are a clean refusal or a valid file;
  output is atomic and read back; the converter was confirmed not to import torch.
* Design choices: the allow-list in the converter is fixed in code, not taken from the policy;
  zip members are never extracted to disk (no path traversal surface); storage keys must be digits.
* Not covered: pure-Python copying of non-contiguous tensors is slow above a few million elements
  (capped at 20M, then refused); a view with stride 0 can expand a tiny checkpoint into a large output,
  bounded only by `--max-size`.

* **Found by the converter benchmark, fixed after 0.5.1:** `_read_capped` called `read(max_bytes + 1)`, which
  allocates the whole size cap up front: about 2 GB of memory to refuse an empty file in `convert` (8 GiB cap)
  and 512 MiB per call in `load`. It now reads only the file's real size. Regression test added.

* **Converter speed pass, after 0.5.1:** the output is now hashed on a worker thread while it is written and
  read back once (one sha256 over exactly the bytes sent to disk, compared with the digest taken while
  writing) instead of per tensor plus whole file; tensor data is passed as memoryviews, not copies.
  Same guarantees: structural validation, atomic rename, nothing left behind on failure. New tests
  corrupt the read-back (flipped, short and extra byte) and check the returned digest. Peak memory
  on a single 512 MB tensor halved.

* **Found while testing the 0.5.2 release, fixed after it:** a file whose module name or error text held a
  character the console cannot encode (for example a combining cedilla on a Windows cp1252 console) made
  `scan`, `load` and `convert` print a `UnicodeEncodeError` traceback instead of the verdict. The refusal and
  exit code were right, but a hostile file should never be able to break the report. Output streams now
  escape unencodable characters (`backslashreplace`). Present in every release before the fix.

## Sharded folder conversion (0.6.0)

* `convert` accepts a model folder (single or sharded PyTorch checkpoint) and writes the safetensors layout,
  an index and a manifest of hashes. The index is treated as hostile: size cap, strict structure, plain file
  names only (tested with `../`, absolute paths, drive letters, NUL, newline, hidden names), each shard must
  hold exactly the listed tensors. Output is built in a temporary folder and moved into place at the end.
* Checked: 22 stdlib-only tests (layout, manifest hashes, symlinks, hostile indexes, an unsafe shard,
  existing-output rules, failure on the last shard keeps an existing output, CLI), a 200-case mutation fuzz
  of the index bytes, and a real-torch test that rebuilds a model from converted shards with the official
  loader and gets identical outputs. A 384 MB, three-shard model converted with a peak of 89 MB.
* Not covered: safetensors-to-pytorch.

## Resource-limited loading (0.7.0)

* `--sandbox` / `--limit-*` / `load_verified(limits=...)` unpickle in a child process with memory, CPU and
  wall-clock limits. The child's reply is scanned and re-read with the allow-list unpickler, so the parent
  never reads bytes the original file controls.
* A bug found while testing it: after a wall-clock kill the parent waited on the pipes without a timeout,
  and when the full suite ran with output piped, one test hung for minutes. Pipe draining after a kill
  now has a 10 s cap. A first memory test (a 25-million-item list) also took 290 s because of the
  Windows commit-limit behaviour; it was replaced with smaller, faster cases (the file takes about 40 s).
* Checked: 22 tests (round trip, allow list applied in the child, memory/CPU/wall/output limits, child
  killed and not left running, scrubbed environment, planted `json.py`/`PYTHONPATH` ignored, forged and
  garbage child replies including a memo bomb refused, CLI). Run on Python 3.13, 3.10 and with real torch.
* Not covered: the Linux `setrlimit` path was not run locally (CI only); macOS has no memory limit;
  file and network access from the child are not blocked.

## Copying config and tokenizer files (0.10.0)

* Folder conversion copies a fixed list of data file names, never `.py` or pickle files. The copied bytes and
  their sha256 go in `modelgate-manifest.json`. Symlinks leading outside the model folder (or the HF cache's
  `blobs`) are not followed, so a hostile folder cannot pull a private file into the output.
* The files are only checked for being parseable JSON (where named `.json`). Their contents, including chat
  templates, are not otherwise vetted.
* Checked on one real model (`hf-internal-testing/tiny-random-bert`): 101 tensors identical, copied files
  identical, and `transformers` gave identical outputs from the converted folder.

## Scanning Hugging Face models by name (0.9.0)

* `modelgate scan hf:org/model` lists a repository at a resolved commit and scans its files one at a time.
  Standard library only (`urllib`), HTTPS only, including redirects; no token is read or sent.
* What the server says is not trusted: file names are never used as local paths, the next-page link must
  stay on the Hub, sizes are enforced while streaming, and LFS sha256 values are compared when listed.
  Anything skipped, short, long or mismatched is `suspicious`.
* Tested against a fake Hub only. Not covered: private or gated repositories, and pickle files under other
  extensions (the same limit as scanning a folder).

## Scan bypass through the stack simulation, and the argument-type check (0.8.3)

* **Scanner bypass, found by a new test and fixed.** For opcodes that consume a marked group (TUPLE, LIST, DICT,
  APPENDS, SETITEMS, ...) the scanner popped one item too many from below the mark. A crafted pickle could make
  the scanner resolve an allow-listed import while Python resolved a different one, so `scan` reported
  `no-issues-found`. Confirmed on 0.8.2 with a harmless target. `load` and `convert` were not affected: their
  unpicklers check every import against the allow list themselves. The GitHub Action and pre-commit hook only
  scan, so they were affected.
* `tests/test_stack_differential.py` compares the scanner with Python's unpickler (imports stubbed, nothing
  runs) on 60,000 random pickles; a one-off run of 980,000 more found no case the scanner called clean.
  This covers the generated opcode mix, not every possible pickle.
* New `argument-type` finding: a container class (`OrderedDict`, `Counter`, `deque`, `dict`, `list`, `tuple`,
  `set`, `frozenset`) called with a string, bytes or another call's result, whatever the text says. Pickle never
  writes that. Unlike `embedded-code` it does not depend on the string looking like Python. A payload wrapped
  in a list first would not trigger it.

## Evaluation on the ShadowPickle authors' example models (0.8.2)

* Scanned only (never unpickled): 32 example files the paper's authors published, 26 small pickles from a
  Hugging Face repo, one 17 MB checkpoint from the same repo, and 5 checkpoints of 17 MB from a GitHub repo.
  The 510 MB to 13 GB checkpoints and the full PickleBench set were not downloaded.
* First run: 10 unsafe, 19 suspicious, **3 clean (misses)**. The misses were the "overwritten module"
  samples: `collections.OrderedDict("<python source>")`. The class is on the allow-list and the attack relies on
  the victim's environment replacing that module, so the opcodes look ordinary.
* Fix: a string constant that parses as Python source and imports something or calls open/exec/os/socket... is
  now an `embedded-code` finding (suspicious). The text is parsed with `ast`, never run. After the fix:
  10 unsafe, 22 suspicious, 0 clean.
* One file could not be opened by the operating system on the test machine; it is reported as suspicious
  (`io-error`), which is the fail-closed result, but it was not analysed.
* This is a check against the authors' examples, not a detection rate. A rule written after seeing the samples
  catches those samples; the paper's other variants and PickleBench may evade it. "Suspicious" files are
  refused by `load` and fail `scan` by default; they are not proven malicious.

## Old-format PyTorch checkpoints (0.8.1)

* Found by converting a real model: `sshleifer/tiny-gpt2` uses the pre-zip format and was refused with a
  misleading "not a dictionary of tensors". It is now read: the five header pickles (magic, protocol,
  system info, object, storage keys) are located with `pickletools`, scanned and parsed one by one, the
  header ones with an unpickler that allows no globals, the object with the same inert unpickler as zip files.
* Storage lengths must match the pickle, storages must exactly fill the file, keys must match the tensors.
  Storage views, big-endian files and the tar format are refused. Tests: 8 hand-built files (malicious global,
  memo-bomb, truncation, trailing data, bad magic, random byte flips) and 2 real-torch round trips.
* Not re-checked on the real GPT-2 file after the fix (the re-download was blocked); real-torch round trips
  cover the format instead.

## GitHub Action and pre-commit hook (0.8.0)

* `action.yml` (composite) runs `tools/action_scan.py`. Inputs are read from the environment and validated:
  values starting with `-` are refused, `allow` entries must contain `:`, and a SARIF path that is absolute
  or leaves the workspace is refused. My first version of that check used `os.path.isabs`, which on Windows
  treats `/etc/x` as relative; found by a test, now rejected explicitly.
* The scanner used to report a safetensors file saved as `.bin` as `suspicious` (a parse error), which would
  make the hook noisy. A strictly valid safetensors file, or a validated Git LFS pointer, now reports `info`.
  Only the parse-error is replaced for safetensors; any other finding is kept (tested with a dangerous finding
  plus a valid safetensors file, and with a pickle followed by safetensors bytes, which stays `unsafe`).
* Checked: 17 tests; the manifest with `pre-commit validate-manifest`; the hook through real pre-commit
  (`try-repo` and a config with `args`) on good, unsafe, suspicious, safetensors and LFS files. The action
  itself can only run on GitHub: a CI job (`integrations`) runs it from the commit on benign and unsafe samples,
  and runs `pre-commit try-repo`. Until that job has passed on GitHub, the action is untested there.

## Allow-list helper, `modelgate imports` (0.11.0)

The risk in a helper like this is that it turns a hostile file into an allow list. So:

- The draft is inert: its names are under `review`, which `load_policy` rejects, until a person edits it.
- `*` is never offered (it would allow a whole module), nor are dangerous imports, indirection helpers,
  dotted paths, or names that are not plain ASCII identifiers (a Cyrillic letter can imitate `os`).
- No draft is written when the verdict is `unsafe`, and an input file is never overwritten.

What it cannot do: the deny list is incomplete, so a name marked `review` may still be harmful. Imports in
data the scanner could not parse are not listed; the parse error is shown instead. 10 tests.

## File, network and process blocking in the sandbox (0.12.0)

The child now installs an audit hook (`modelgate/guard.py`) before unpickling. It denies writes, reads and
directory listings outside `sys.path`, sockets, new processes, `ctypes`, and file removal or renaming.
A denied attempt is remembered, so catching the exception does not let the load succeed. Imports made by
`find_class` are exempt. 8 tests, each with a harmless probe class.

Limits: audit hooks are not a security boundary against native code or against code that already runs
arbitrary Python. Files inside Python's import folders stay readable. Not tried: a large set of real
third-party model classes, which may read files while loading and would now be refused under `--sandbox`.

## Still not covered

* Not run against ShadowPickle's attack samples or PickleBench; nothing here is a claim about them.
* Differential testing used my generators. It found real bugs, but passing it is not a proof.
* The probe after a parse failure is heuristic (regex plus a name list), not a second full parser.
* Legacy torch files with several concatenated pickles are scanned, but a malicious pickle placed
  where only the multi-pickle loader would read it, and which pickletools cannot parse, relies on the probe.
* Formats not parsed: compressed pickles, joblib with compression, Keras/HDF5 lambdas, ONNX custom ops.
* `scan` hashes and scans through one open file, then hashes the path again and reports `changed-during-scan`
  if it differs. A change made and undone entirely between the two hashes is still not detected.
  Load exactly the file you scanned and compare hashes.
* CI file (`.github/workflows/test.yml`) is written but has not been run on GitHub.
