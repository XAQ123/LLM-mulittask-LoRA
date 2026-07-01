# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | per-example gradient smoke test | NumPy toy LoRA | 3 toy tasks | gradient shape, loss | MUST | DONE | mean per-sample grad matched batch grad exactly; `max_abs_diff=0.0` |
| R002 | M0 | projection constraint test | SampleGuard hard projection | synthetic conflict batch | dot constraints | MUST | DONE | protected-task constraints passed for conflicts with tasks 1 and 2 |
| R003 | M0 | runtime profile | vanilla vs SampleGuard toy LoRA | 3 toy tasks | step time, loss | MUST | DONE | SampleGuard loss decreased more, but projection adds CPU overhead; see `results/m0_sanity_latest.json` |
| R004 | M1 | vanilla baseline | multi-task LoRA | GLUE/SuperGLUE | avg, worst | MUST | DONE | Joint r8 avg 0.8774, worst 0.8394; rank sweep completed |
| R005 | M1 | task-balanced baseline | balanced LoRA | GLUE/SuperGLUE | avg, worst | MUST | TODO | same steps as R004 |
| R006 | M1 | PCGrad baseline | PCGrad on LoRA params | GLUE/SuperGLUE | avg, worst | MUST | CODE_READY | optional `pcgrad` mode implemented; not part of Ortho-LoRA paper's original baseline table |
| R007 | M1 | CAGrad baseline | CAGrad on LoRA params | GLUE/SuperGLUE | avg, worst | MUST | TODO | if implementation stable |
| R008 | M1 | Ortho-LoRA baseline | Ortho-LoRA reproduction | GLUE/SuperGLUE | avg, worst, NTR | MUST | DONE | Ortho r8 avg 0.8815, worst 0.8400; rank sweep completed |
| R009 | M1 | single-task upper reference | per-task LoRA | GLUE/SuperGLUE | per-task score | MUST | DONE | MNLI 0.8737, QQP 0.8719, SST-2 0.9335 |
| R010 | M2 | main controlled method | SampleGuard-param | GLUE/SuperGLUE | avg, worst, NTR | MUST | DONE | SampleGuard r8 avg 0.8816, worst 0.8468; improves worst over Ortho r8 by 0.0068 |
| R011 | M2 | soft projection | SampleGuard-soft | GLUE/SuperGLUE | avg, worst | MUST | TODO | gamma sweep |
| R012 | M2 | threshold sweep | tau 0/0.05/0.1 | GLUE/SuperGLUE | avg, worst, ratio | MUST | TODO | pick main tau |
| R013 | M2 | source preservation | no-preserve ablation | GLUE/SuperGLUE | avg, worst | MUST | TODO | tests C3 |
| R014 | M2 | deltaW projection | induced update projection | GLUE/SuperGLUE | avg, worst, cost | MUST | TODO | geometry ablation |
| R015 | M3 | sample filtering baseline | gradient-sim filtering | GLUE/SuperGLUE | avg, worst | MUST | TODO | LESS-style |
| R016 | M3 | sample reweighting baseline | gradient-sim weights | GLUE/SuperGLUE | avg, worst | MUST | TODO | no projection |
| R017 | M3 | GIST-style selection | subspace selection | GLUE/SuperGLUE | avg, worst, cost | MUST | TODO | if feasible |
| R018 | M3 | online vs offline | matched compute comparison | GLUE/SuperGLUE | avg, worst, cost | MUST | TODO | key novelty isolation |
| R019 | M4 | 7B vanilla | LLaMA2/Mistral QLoRA | SuperNI-16 | avg, worst, NTR | MUST | TODO | main setting |
| R020 | M4 | 7B Ortho-LoRA | Ortho-LoRA QLoRA | SuperNI-16 | avg, worst, NTR | MUST | TODO | strongest baseline |
| R021 | M4 | 7B SampleGuard | SampleGuard QLoRA | SuperNI-16 | avg, worst, NTR | MUST | TODO | compare R019/R020 |
| R022 | M4 | 7B data selection baseline | LESS/GIST-style | SuperNI-16 | avg, worst | MUST | TODO | matched budget |
| R023 | M4 | 32-task vanilla | QLoRA | SuperNI-32 | avg, worst | MUST | TODO | scale-up |
| R024 | M4 | 32-task Ortho-LoRA | Ortho-LoRA | SuperNI-32 | avg, worst | MUST | TODO | scale-up |
| R025 | M4 | 32-task SampleGuard | SampleGuard | SuperNI-32 | avg, worst | MUST | TODO | scale-up |
| R026 | M4 | seed repeat | best 7B configs | SuperNI-16 | mean/std | MUST | TODO | at least 3 seeds if budget |
| R027 | M5 | conflict heatmap | logging analysis | GLUE/SuperNI | cosine matrix | MUST | TODO | Figure 2 |
| R028 | M5 | projection ratio analysis | SampleGuard logs | GLUE/SuperNI | ratio, norm | MUST | TODO | Figure 3 |
| R029 | M5 | EMA ablation | no-EMA/current batch | GLUE | avg, worst | MUST | TODO | reference stability |
| R030 | M5 | LoRA rank ablation | r=8/16/32 | GLUE/SuperNI | avg, worst, cost | NICE | TODO | appendix |
| R031 | M6 | held-out SuperNI eval | best checkpoints | unseen tasks | avg | NICE | TODO | generalization |
| R032 | M6 | BBH subset eval | best checkpoints | BBH subset | exact/acc | NICE | TODO | appendix |
