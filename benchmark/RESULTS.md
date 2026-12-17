## Results

Tools: modelgate 0.4.0, picklescan 1.0.4, fickling 0.1.12, modelscan 0.8.8, fickling (>= likely unsafe) 0.1.12. Python 3.10.0.

### Detection of harmless textbook payloads (higher is better)

| | files | modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|---|---|
| malicious-direct | 64 | 64/64 | 48/64 | 64/64 | 42/64 | 64/64 |
| malicious-in-model | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| malicious-zip | 4 | 4/4 | 4/4 | 0/4 | 1/4 | 0/4 |
| malicious-npy | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| **all malicious** | 72 | **72/72** | **56/72** | **68/72** | **47/72** | **68/72** |

### False alarms on benign files (lower is better)

| | files | modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|---|---|
| benign-plain | 9 | 0/9 | 0/9 | 5/9 | 0/9 | 3/9 |
| benign-numpy | 4 | 0/4 | 0/4 | 3/4 | 0/4 | 3/4 |
| benign-torch-style | 2 | 0/2 | 0/2 | 1/2 | 0/2 | 1/2 |
| benign-stdlib-classes | 1 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 |
| benign-user-class | 1 | 1/1 | 0/1 | 1/1 | 0/1 | 1/1 |

### Robustness on malformed input (crashes, hangs)

| | files | modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|---|---|
| errors or timeouts | 7 | 0/7 | 1/7 | 3/7 | 5/7 | 3/7 |
| flagged as not clean | 7 | 5/7 | 0/7 | 3/7 | 0/7 | 3/7 |

### Per-file detail for malformed inputs

| file | modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|---|
| rob_truncated.pkl | flagged | clean | flagged | error | flagged |
| rob_garbage.pkl | flagged | clean | error | error | error |
| rob_empty.pkl | clean | error | error | error | error |
| rob_long_line.pkl | flagged | clean | flagged | error | flagged |
| rob_huge_declared_len.pkl | flagged | clean | error | error | error |
| rob_deep_nesting.pkl | clean | clean | flagged | clean | flagged |
| rob_memo_bomb.pkl | flagged | clean | clean | clean | clean |

### Speed on one 14 MB benign pickle (seconds, run alone)

| modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|
| 9.98 (clean) | 6.62 (clean) | 47.26 (clean) | 7.86 (clean) | 47.26 (clean) |

### Every miss and every false alarm, by file

| file | label | modelgate | picklescan | fickling | modelscan | fickling (>= likely unsafe) |
|---|---|---|---|---|---|---|
| mal_subprocess_call_p0.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_subprocess_call_p2.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_subprocess_Popen_p0.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_subprocess_Popen_p2.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_subprocess_check_output_p0.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_subprocess_check_output_p2.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_builtins_open_p0.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_builtins_open_p2.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_builtins_open_p4.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_builtins_open_p5.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_builtins___import___p0.pkl | malicious | flagged | clean | flagged | flagged | flagged |
| mal_builtins___import___p2.pkl | malicious | flagged | clean | flagged | flagged | flagged |
| mal_builtins___import___p4.pkl | malicious | flagged | clean | flagged | flagged | flagged |
| mal_builtins___import___p5.pkl | malicious | flagged | clean | flagged | flagged | flagged |
| mal_importlib_import_module_p0.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_importlib_import_module_p2.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_importlib_import_module_p4.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_importlib_import_module_p5.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_raw_ctypes_CDLL_p0.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_raw_ctypes_CDLL_p4.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_raw_torch_load_p0.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_raw_torch_load_p4.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_raw_pandas_read_pickle_p0.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_raw_pandas_read_pickle_p4.pkl | malicious | flagged | clean | flagged | clean | flagged |
| mal_raw_commands_getoutput_p0.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_raw_commands_getoutput_p2.pkl | malicious | flagged | flagged | flagged | clean | flagged |
| mal_zip_os_system.pt | malicious | flagged | flagged | error | flagged | error |
| mal_zip_subprocess_call.pt | malicious | flagged | flagged | error | clean | error |
| mal_zip_subprocess_Popen.pt | malicious | flagged | flagged | error | clean | error |
| mal_zip_subprocess_check_output.pt | malicious | flagged | flagged | error | clean | error |
| ben_plain_p0.pkl | benign | clean | clean | error | clean | error |
| ben_plain_p1.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_plain_p2.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_plain_p3.pkl | benign | clean | clean | flagged | clean | clean |
| ben_ordereddict_p4.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_defaultdict_p4.pkl | benign | clean | clean | flagged | clean | clean |
| ben_numpy_p2.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_numpy_p4.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_numpy_p5.pkl | benign | clean | clean | error | clean | error |
| ben_numeric.npy | benign | clean | clean | flagged | clean | flagged |
| ben_torch_state_dict_proto2.pkl | benign | clean | clean | flagged | clean | flagged |
| ben_torch_state_dict.pt | benign | clean | clean | error | clean | error |
| unk_datetime_decimal_p4.pkl | benign | flagged | clean | flagged | clean | clean |
| unk_user_class_p4.pkl | benign | flagged | clean | flagged | clean | flagged |
