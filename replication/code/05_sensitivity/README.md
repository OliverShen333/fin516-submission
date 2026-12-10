# Leg evaluations and sensitivity analyses

Inputs: Frozen development and 2026 predictions plus stored feature/event caches.

Outputs: Physical-leg metrics, lead-D comparisons, robustness and referee tables.

Runtime: Scale core pilot approximately 84 seconds; recorded memory/time limits are in slurm/resources.json. End-to-end stage unverified.

Commands: use the ordered commands in [PIPELINE](../../PIPELINE.md), with the source-specific Slurm template in [resources.json](../../slurm/resources.json). Full raw-stage execution has not been verified.

Copied scripts:

- `code/05_sensitivity/binance_tick/assemble.py`
- `code/05_sensitivity/binance_tick/compute.py`
- `code/05_sensitivity/binance_tick/inspect_subtick.py`
- `code/05_sensitivity/block_sens/compute.py`
- `code/05_sensitivity/block_sens/validate.py`
- `code/05_sensitivity/event_def_sens/boundary.py`
- `code/05_sensitivity/event_def_sens/cost.py`
- `code/05_sensitivity/event_def_sens/models.py`
- `code/05_sensitivity/event_def_sens/p93_update.py`
- `code/05_sensitivity/event_def_sens/pilot.py`
- `code/05_sensitivity/event_def_sens/pipeline.py`
- `code/05_sensitivity/event_def_sens/summarize.py`
- `code/05_sensitivity/ffill_entry/evaluate.py`
- `code/05_sensitivity/ffill_entry/p90_update.py`
- `code/05_sensitivity/ffill_entry/pilot_evaluate.py`
- `code/05_sensitivity/ffill_entry/pipeline.py`
- `code/05_sensitivity/lead_d_base/compute.py`
- `code/05_sensitivity/lead_d_base/p91_update.py`
- `code/05_sensitivity/leg_data/finalize.py`
- `code/05_sensitivity/leg_data/run.py`
- `code/05_sensitivity/models_v13/common.py`
- `code/05_sensitivity/models_v13/fit.py`
- `code/05_sensitivity/models_v13/signal_wf_v9_original.py`
- `code/05_sensitivity/od_interact/finalize.py`
- `code/05_sensitivity/od_interact/p89_update.py`
- `code/05_sensitivity/od_interact/run.py`
- `code/05_sensitivity/ols_groups/run.py`
- `code/05_sensitivity/oos_adapted/build_lags_2026.py`
- `code/05_sensitivity/oos_adapted/build_lags_frozen.py`
- `code/05_sensitivity/oos_adapted/driver.py`
- `code/05_sensitivity/oos_adapted/fit_adapted.py`
- `code/05_sensitivity/oos_adapted/fit_frozen.py`
- `code/05_sensitivity/oos_adapted/lag_validate.py`
- `code/05_sensitivity/oos_adapted/prepare_adapted.py`
- `code/05_sensitivity/oos_adapted/reconcile.py`
- `code/05_sensitivity/p2_spotled/run.py`
- `code/05_sensitivity/pred_fall/compute.py`
- `code/05_sensitivity/pred_fall/diagnose_E.py`
- `code/05_sensitivity/pred_fall/supplement.py`
- `code/05_sensitivity/ratio_robust/compute.py`
- `code/05_sensitivity/referee_pkg1/common_ref.py`
- `code/05_sensitivity/referee_pkg1/economics_c.py`
- `code/05_sensitivity/referee_pkg1/evaluate_a.py`
- `code/05_sensitivity/referee_pkg1/evaluate_dispatch.py`
- `code/05_sensitivity/referee_pkg1/fit.py`
- `code/05_sensitivity/referee_pkg1/formation_b.py`
- `code/05_sensitivity/referee_pkg1/pilot.py`
- `code/05_sensitivity/referee_pkg1/reconcile_c.py`
- `code/05_sensitivity/referee_pkg2/c_tables.py`
- `code/05_sensitivity/referee_pkg2/d_tables.py`
- `code/05_sensitivity/referee_pkg2/e_close.py`
- `code/05_sensitivity/referee_pkg2/e_diagnose.py`
- `code/05_sensitivity/referee_pkg2/e_pilot.py`
- `code/05_sensitivity/referee_pkg2/e_refit.py`
- `code/05_sensitivity/referee_pkg2/general_batch.py`
- `code/05_sensitivity/referee_pkg2/general_cache.py`
- `code/05_sensitivity/referee_pkg2/general_models.py`
- `code/05_sensitivity/referee_pkg2/general_prepare.py`
- `code/05_sensitivity/referee_pkg2/horizon_final23.py`
- `code/05_sensitivity/referee_pkg2/legacy.py`
- `code/05_sensitivity/referee_pkg2/legacy_batch.py`
- `code/05_sensitivity/referee_pkg2/metadata_close.py`
- `code/05_sensitivity/referee_pkg2/post_basic.py`
- `code/05_sensitivity/referee_pkg2/post_final.py`
- `code/05_sensitivity/referee_pkg2/probe.py`
- `code/05_sensitivity/referee_pkg2/repair_e_cache.py`
- `code/05_sensitivity/referee_pkg2/tables.py`
- `code/05_sensitivity/referee_pkg2/trees.py`
- `code/05_sensitivity/referee_pkg2/trees_batch.py`
- `code/05_sensitivity/referee_pkg2/trees_tail.py`
- `code/05_sensitivity/rerun23_lead/aggregate.py`
- `code/05_sensitivity/rerun23_lead/common.py`
- `code/05_sensitivity/rerun23_lead/fit.py`
- `code/05_sensitivity/rerun23_lead/ic_increment.py`
- `code/05_sensitivity/rerun23_lead/legacy_gate.py`
- `code/05_sensitivity/rerun23_lead/monthly.py`
- `code/05_sensitivity/rerun23_lead/periods.py`
- `code/05_sensitivity/rerun23_lead/submit_tail.py`
- `code/05_sensitivity/role_lags/run.py`
- `code/05_sensitivity/scale_diag/audit.py`
- `code/05_sensitivity/scale_diag/decompose.py`
- `code/05_sensitivity/scale_diag/finalize.py`
- `code/05_sensitivity/scale_diag/run.py`
- `code/05_sensitivity/scale_diag/table.py`
- `code/05_sensitivity/scale_diag/verify.py`
- `code/05_sensitivity/sensitivity/compute.py`
- `code/05_sensitivity/sensitivity/leader_P1.py`
- `code/05_sensitivity/slopes_direct/run.py`
- `code/05_sensitivity/supp23/aggregate.py`
- `code/05_sensitivity/supp23/common.py`
- `code/05_sensitivity/supp23/composition.py`
- `code/05_sensitivity/supp23/run.py`
- `code/05_sensitivity/zero_share/count.py`
- `code/05_sensitivity/zero_share/p94_update.py`
