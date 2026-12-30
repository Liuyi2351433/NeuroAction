# Training logs

Each file contains the original configuration and progress messages. See the [run settings and checkpoint filenames](../README.md#representative-runs) for the full comparison.

**Stage 1 · Motion tokenizer training** — [FBM, 32 codes](run_32_3.log) · [FR, 12 codes](run_FR_VQ12.log)

**Subject-specific EEG decoding**

| Dataset | Subject | Token prediction | Geometric refinement |
| --- | --- | --- | --- |
| FBM | 10 | [Stage 2](run_nips_10_fbm.log) | [Stage 3](run_nips_GF10_fbm.log) |
| TM | 07 | [Stage 2](run_nips_07_TM.log) | [Stage 3](run_nips_f07_TM.log) |
| FR | 05 | [Stage 2](run_nips_05_FR.log) | — |

An em dash (—) means no log is included for that stage.
