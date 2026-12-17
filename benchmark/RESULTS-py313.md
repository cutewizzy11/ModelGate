## Results

Tools: modelgate 0.4.0, picklescan 1.0.5, fickling 0.1.13, fickling (>= likely unsafe) 0.1.13. Python 3.13.15.

### Detection of harmless textbook payloads (higher is better)

| | files | modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|---|---|
| malicious-direct | 64 | 64/64 | 48/64 | 64/64 | 64/64 |
| malicious-in-model | 3 | 3/3 | 3/3 | 3/3 | 3/3 |
| malicious-zip | 4 | 4/4 | 4/4 | 0/4 | 0/4 |
| malicious-npy | 1 | 1/1 | 0/1 | 1/1 | 1/1 |
| **all malicious** | 72 | **72/72** | **55/72** | **68/72** | **68/72** |

### False alarms on benign files (lower is better)

| | files | modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|---|---|
| benign-plain | 9 | 0/9 | 0/9 | 4/9 | 4/9 |
| benign-numpy | 4 | 0/4 | 0/4 | 3/4 | 3/4 |
| benign-torch-style | 2 | 0/2 | 0/2 | 1/2 | 1/2 |
| benign-stdlib-classes | 1 | 1/1 | 0/1 | 0/1 | 0/1 |
| benign-user-class | 1 | 1/1 | 0/1 | 1/1 | 1/1 |

### Robustness on malformed input (crashes, hangs)

| | files | modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|---|---|
| errors or timeouts | 7 | 0/7 | 1/7 | 3/7 | 3/7 |
| flagged as not clean | 7 | 5/7 | 0/7 | 3/7 | 3/7 |

### Per-file detail for malformed inputs

| file | modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|---|
| rob_truncated.pkl | flagged | clean | flagged | flagged |
| rob_garbage.pkl | flagged | clean | error | error |
| rob_empty.pkl | clean | error | error | error |
| rob_long_line.pkl | flagged | clean | flagged | flagged |
| rob_huge_declared_len.pkl | flagged | clean | error | error |
| rob_deep_nesting.pkl | clean | clean | flagged | flagged |
| rob_memo_bomb.pkl | flagged | clean | clean | clean |

### Speed on one 14 MB benign pickle (seconds, run alone)

| modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|
| 3.2 (clean) | 5.03 (clean) | 37.47 (clean) | 37.47 (clean) |

### Every miss and every false alarm, by file

| file | label | modelgate | picklescan | fickling | fickling (>= likely unsafe) |
|---|---|---|---|---|---|
| mal_builtins_open_p0.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins_open_p2.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins_open_p4.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins_open_p5.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins___import___p0.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins___import___p2.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins___import___p4.pkl | malicious | flagged | clean | flagged | flagged |
| mal_builtins___import___p5.pkl | malicious | flagged | clean | flagged | flagged |
| mal_importlib_import_module_p0.pkl | malicious | flagged | clean | flagged | flagged |
| mal_importlib_import_module_p2.pkl | malicious | flagged | clean | flagged | flagged |
| mal_importlib_import_module_p4.pkl | malicious | flagged | clean | flagged | flagged |
| mal_importlib_import_module_p5.pkl | malicious | flagged | clean | flagged | flagged |
| mal_raw_torch_load_p0.pkl | malicious | flagged | clean | flagged | flagged |
| mal_raw_torch_load_p4.pkl | malicious | flagged | clean | flagged | flagged |
| mal_raw_pandas_read_pickle_p0.pkl | malicious | flagged | clean | flagged | flagged |
| mal_raw_pandas_read_pickle_p4.pkl | malicious | flagged | clean | flagged | flagged |
| mal_zip_os_system.pt | malicious | flagged | flagged | error | error |
| mal_zip_subprocess_call.pt | malicious | flagged | flagged | error | error |
| mal_zip_subprocess_Popen.pt | malicious | flagged | flagged | error | error |
| mal_zip_subprocess_check_output.pt | malicious | flagged | flagged | error | error |
| mal_object_array.npy | malicious | flagged | error | flagged | flagged |
| ben_plain_p0.pkl | benign | clean | clean | error | error |
| ben_plain_p1.pkl | benign | clean | clean | flagged | flagged |
| ben_plain_p2.pkl | benign | clean | clean | flagged | flagged |
| ben_plain_p3.pkl | benign | clean | clean | flagged | flagged |
| ben_ordereddict_p4.pkl | benign | clean | clean | flagged | flagged |
| ben_numpy_p2.pkl | benign | clean | clean | flagged | flagged |
| ben_numpy_p4.pkl | benign | clean | clean | flagged | flagged |
| ben_numpy_p5.pkl | benign | clean | clean | error | error |
| ben_numeric.npy | benign | clean | error | flagged | flagged |
| ben_torch_state_dict_proto2.pkl | benign | clean | clean | flagged | flagged |
| ben_torch_state_dict.pt | benign | clean | clean | error | error |
| unk_datetime_decimal_p4.pkl | benign | flagged | clean | clean | clean |
| unk_user_class_p4.pkl | benign | flagged | clean | flagged | flagged |
