# Reproduce the JAG manuscript results

These scripts, protocols and output tables accompany *Signed Learned Costs for Network-Flow InSAR Phase Unwrapping: C-Band Failure Tails and Cross-Band Limits*.

| Manuscript experiment | Released evidence |
| --- | --- |
| Three-seed C-band signedness | [Aggregate report](retraining/cband_report.json), [nine runs and per-scene scores](retraining/cband/) |
| Matched-wavelength training | [Aggregate report](retraining/factorial_report.json), [six runs and per-field scores](retraining/factorial/) |
| Fixed-checkpoint pipeline comparison and SNAPHU tuning | [Calibration grid, test scores and selection](fixed_benchmark/) |
| Mechanism holdouts and synthetic cost stress | [Holdouts](mechanism_holdouts/) and [stress-test scores](cost_model_stress/) |
| LB-DLPU training targets and scoring conventions | [Training and evaluation results](lbdlpu/), [crossed scoring replay](lbdlpu/crossed_slip_scoring_20261128/) |
| Sentinel-1 and Ridgecrest | [Shared-support field comparison](sentinel1/), [GNSS audit](gnss_audit/), [Ridgecrest cost and window sensitivity](ridgecrest/) |
| UAVSAR transfer and the separate pre-adapted transfer diagnostic | [Gulf Coast, California archives, South Napa and the separate factorial](transfer/) |

Run manifests, checkpoint SHA-256 identities and training histories accompany the results. Lab directory prefixes in JSON manifests were replaced with repository-relative paths. Released CSV files retain their original bytes. The [lab environment record](environment.json) lists observed Python and package versions. [Lab code checksums](LAB_CODE_SHA256.txt) cover the core scripts verified against the lab server. To rerun inference from the original C-band checkpoint, supply a local weight file that matches the recorded digest.

## Recompute the headline tables from saved scores

Run from the repository root. This step uses NumPy and Matplotlib and needs no GPU, dataset download, or model weights.

```bash
mkdir -p results/jag_verify
cp -R paper_results/jag_submission/retraining results/jag_verify/retraining
python -m scripts.summarize_signed_cost_retraining results/jag_verify/retraining cband
python -m scripts.summarize_signed_cost_retraining results/jag_verify/retraining factorial
python -m scripts.plot_jag_signedness --out results/jag_verify/figures
```

Compare the regenerated JSON reports with the archived reports. NumPy
versions may differ in the last few digits of floating-point outputs.

The C-band study resamples the same 1,000 scene IDs jointly across arms and seeds. CVaR95 averages the 50 largest mean-aligned scene RMSE values in each arm and seed. The matched-wavelength study resamples base fields jointly across arms and regimes. Its primary result averages the two observation regimes on 333 dense L-band fields under modal integer alignment. Both studies use 10,000 bootstrap draws.

For the C-band influence check, remove scene `000195` jointly from the arms and seeds and recompute each arm's worst-5% mean. For the dense L-band influence check, remove field `428` jointly and recompute the interaction across conditions.

## Rebuild the C-band and matched-wavelength runs

Use the public InSAR-DLPU benchmark and the original C-band checkpoint. Run from the repository root in the GPU environment. The commands assume the standard input directories.

```bash
CB_DATA=data/InSAR-DLPU
EDGE_CKPT=checkpoints/edge_dlpu_clean.pt
RUN=results/jag_retraining
printf '%s  %s\n' c09dbc6c4669ad04b8135253f4dcd02bd91f8e13970d17cf23111348fa7316bc "$EDGE_CKPT" | sha256sum -c -
mkdir -p "$RUN"
python -m scripts.matched_training_data --out "$RUN/matched_pairs" --fields 3000
python -m scripts.run_jag_retraining_queue \
  --source "$EDGE_CKPT" --cband-data "$CB_DATA" --paired-data "$RUN/matched_pairs" \
  --out "$RUN" --gpus 0 1 --workers 4
```

C-band training uses 30,000 scenes, seeds 42, 43 and 44, 25 AdamW epochs, batch size eight and learning rate `2e-4`. The signed and trained-unsigned arms share the Swin backbone and solver. The signed model also produces the probability-neutral and cost-averaged decodes. The matched experiment uses the same seeds, 25 epochs, batch size eight and learning rate `2e-5`. Each band sees 6,000 observations rendered from 3,000 shared training fields, and both start from the original checkpoint. Independent test fields are rendered in both observation regimes and both bands. The [training protocols](retraining/factorial/) record the train and test generator streams and target construction.

## Replay the other comparisons

For the fixed-checkpoint C-band benchmark, the [root README](../../README.md#4-run-the-fair-simulated-benchmark) gives the scoring command. You can reproduce the independent configuration selection from the released tables.

```bash
mkdir -p results/jag_verify
FIXED=paper_results/jag_submission/fixed_benchmark
for metric in mean p95 cvar95; do
  python -m scripts.select_snaphu_config \
    "$FIXED/snaphu_calibration/fair_benchmark_train_eval.csv" \
    "$FIXED/test/fair_benchmark_test.csv" \
    --metric "$metric" --out "results/jag_verify/snaphu-$metric.json"
done
```

The [LB-DLPU dataset](https://huggingface.co/datasets/TheDagbanja/L-Band_DLPU/tree/f8a69ebf3c11bbbce7fabb548831e5991cddab61) uses index SHA-256 `b06fbc6b288fdb8857c54cf5c06eb6d92bc2821bf56cfbc36b9f2ba45037f5dd`. The `lbdlpu_experiment` entry point trains with `--classes 3 --epochs 25 --batch-size 4 --lr 2e-5 --amp` for each of seeds 42–44. It supports `--edge-target released` and `--edge-target observed-congruent`. Its `evaluate` step takes the frozen source and three checkpoints for the selected target regime. The saved manifests give the calibration, cost quantization, checkpoint roster and device settings. For scoring with saved rows:

```bash
python -m scripts.verify_lbdlpu_slip_alignment \
  --evaluation paper_results/jag_submission/lbdlpu/observation_congruent/test \
  --out results/jag_verify/lbdlpu_saved
```

For the full crossed replay, add `--data data/LB_DLPU` and supply relocated checkpoint paths using `--checkpoint RUN=PATH`. Use the published checkpoint hashes to confirm the model inputs. The matched-wavelength experiment and the earlier transfer experiment using LB-DLPU checkpoints have separate tables.

The [field instructions](../../README.md#9-compare-sentinel-1-solutions-on-shared-gnss-support) cover the Sentinel-1, Ridgecrest and GNSS workflow. Copy the three `*_validated_stations.csv` files in [the GNSS audit](gnss_audit/) to the paths in [the field config](../../configs/sentinel1_snaphu_validation.json). The [Ridgecrest run notes](ridgecrest/README.md) document the 128- and 256-pixel expansions. The [UAVSAR manifests and scores](transfer/) record the input acquisition IDs, look factors, phase templates and checkpoint regimes for the `run_transfer_diagnostics`, `run_uavsar_archive_check` and `run_uavsar_real` entry points.
