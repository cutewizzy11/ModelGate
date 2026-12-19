# Converter benchmark results

ModelGate 0.5.1, torch 2.16.0 (CPU), safetensors 0.8.0, Python 3.13.15, Windows, 4 CPUs. See `convert_bench.py` for what is measured and the limits.

## Summary

| | modelgate | torch_safe |
|---|---|---|
| Benign checkpoints converted bit-exactly (of 7) | 7 | 7 |
| Benign: wrong values or invalid output | 0 | 0 |
| Malicious checkpoints refused, nothing written (of 8) | 8 | 8 |
| Malicious checkpoints that produced an output file | 0 | 0 |
| Malformed: clean refusal (of 17) | 17 | 15 |
| Malformed: valid file produced | 0 | 2 |
| Malformed: unclean (crash, timeout, killed, invalid output) | 0 | 0 |

## Every case

| Bucket | Case | modelgate | torch_safe |
|---|---|---|---|
| benign | linear_state_dict | converted | converted |
| benign | many_dtypes | converted | converted |
| benign | scalar_and_empty | converted | converted |
| benign | views_and_strides | converted | converted |
| benign | training_checkpoint | converted | converted |
| benign | shared_weights | converted | converted |
| benign | wide_names | converted | converted |
| hostile | trojan_os_system | refused | refused |
| hostile | trojan_subprocess_call | refused | refused |
| hostile | trojan_builtin_eval | refused | refused |
| hostile | trojan_builtin_exec | refused | refused |
| hostile | trojan_builtin_import | refused | refused |
| hostile | trojan_nested_in_state_dict | refused | refused |
| hostile | trojan_only_payload | refused | refused |
| hostile | handwritten_posix_system | refused | refused |
| malformed | truncated_half | refused | refused |
| malformed | truncated_tail | refused | refused |
| malformed | empty_file | refused | refused |
| malformed | random_bytes | refused | refused |
| malformed | zeros | refused | refused |
| malformed | plain_pickle_dict | refused | refused |
| malformed | data_pkl_corrupt | refused | refused |
| malformed | storage_missing | refused | refused |
| malformed | storage_too_short | refused | refused |
| malformed | storage_too_long | refused | refused |
| malformed | two_data_pkls | refused | refused |
| malformed | shape_past_storage | refused | refused |
| malformed | negative_shape | refused | refused |
| malformed | negative_offset | refused | refused |
| malformed | too_many_dims | refused | converted |
| malformed | memo_bomb_in_data_pkl | refused | refused |
| malformed | stride_zero_expand_128M | refused | converted |

## Speed and memory (median of 3 runs; peak memory is the maximum over the process tree)

| Checkpoint | Size | modelgate time | modelgate peak MB | torch_safe time | torch_safe peak MB |
|---|---|---|---|---|---|
| 64MB_as_64_tensors | 64 MB | 2.58 s | 43 | 14.58 s | 264 |
| 512MB_as_8_tensors | 512 MB | 12.26 s | 280 | 9.67 s | 712 |
| 512MB_single_tensor | 512 MB | 14.77 s | 552 | 13.97 s | 712 |
