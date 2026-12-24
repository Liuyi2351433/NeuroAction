# Training logs

Each file contains the original configuration and progress messages. See the [run settings and checkpoint filenames](../README.md#representative-runs) for the full comparison.

**Stage 1 · Motion tokenizer training** — [FBM, 32 codes](run_32_3.log) · [FR, 12 codes](run_FR_VQ12.log)

**Subject-specific EEG decoding**

| Dataset | Subject | Token prediction | Follow-up run |
| --- | --- | --- | --- |
| FBM | 10 | [Stage 2](run_nips_10_fbm.log) | [Geometric refinement](run_nips_GF10_fbm.log) |
| TM | 07 | [Stage 2](run_nips_07_TM.log) | [Geometric refinement](run_nips_f07_TM.log) |
| FR | 05 | [12-code run](run_nips_05_FR.log) | [Separate 16-code fine-tuning run](run_05_finetune_5_FR.log) |
