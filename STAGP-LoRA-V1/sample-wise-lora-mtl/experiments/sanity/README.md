# M0 Sanity Experiments

This directory contains the first executable bridge from the ARIS experiment
plan to code.

Run:

```powershell
& 'F:\skills安装\.aris\bin\python3.cmd' experiments\sanity\run_m0_sanity.py
```

Covered tracker items:

- `R001`: per-example LoRA gradient smoke test.
- `R002`: guarded projection constraint test.
- `R003`: vanilla vs SampleGuard toy runtime profile.

This stage intentionally uses a NumPy toy LoRA model rather than HuggingFace
models. It validates the math and logging path before spending GPU time.

