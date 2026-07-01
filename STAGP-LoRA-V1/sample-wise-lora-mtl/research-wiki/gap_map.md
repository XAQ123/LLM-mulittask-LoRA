# Gap Map

_Field gaps with stable IDs._

## G1: Task-level LoRA projection is too coarse

Existing multi-task gradient surgery methods and Ortho-LoRA operate mainly on
task-level gradients. They may over-correct a whole task even when only a subset
of its samples conflicts with another task.

- Status: unresolved
- Linked idea: idea:sampleguard_lora
- Evidence to seek: sample-to-task conflict sparsity heatmap

## G2: Offline gradient-based instruction data selection does not correct online conflicts

LESS, GIST, and GRADFILTERING use gradient features to select useful instruction
data. They do not directly handle the training-time case where a useful sample
helps its source task but hurts a protected task.

- Status: unresolved
- Linked idea: idea:sampleguard_lora
- Evidence to seek: online projection vs filtering/reweighting comparison

## G3: LoRA projection geometry for per-example updates is under-tested

Parameter-space projection over flattened `A/B` gradients may be unstable under
LoRA's bilinear parameterization. It is unclear whether induced `Delta W` or
subspace projection is necessary for sample-level gradient surgery.

- Status: unresolved
- Linked idea: idea:sampleguard_lora
- Evidence to seek: parameter-space vs `Delta W` vs subspace ablation
