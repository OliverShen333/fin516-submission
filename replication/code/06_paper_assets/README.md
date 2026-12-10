# Paper assets

Inputs: stored_results, frozen ledger values and manuscript source.

Outputs: Eleven figures, all generated table fragments and the 40-page PDF.

Runtime: Approximately 66 seconds in the initial local rebuild, including rendered comparison.

Commands: use the ordered commands in [PIPELINE](../../PIPELINE.md), with the source-specific Slurm template in [resources.json](../../slurm/resources.json). Full raw-stage execution has not been verified.

Copied scripts:

- `code/06_paper_assets/figures/fig_calibration.py`
- `code/06_paper_assets/figures/fig_conv.py`
- `code/06_paper_assets/figures/fig_coverage.py`
- `code/06_paper_assets/figures/gen_quartile_table.py`
- `code/06_paper_assets/figures/fig_general.py`
- `code/06_paper_assets/figures/fig_gross.py`
- `code/06_paper_assets/figures/fig_horizon.py`
- `code/06_paper_assets/figures/fig_lead_ic.py`
- `code/06_paper_assets/figures/fig_models.py`
- `code/06_paper_assets/figures/fig_monthly_legs.py`
- `code/06_paper_assets/figures/fig_regime.py`
- `code/06_paper_assets/figures/fig_walkforward.py`
- `code/06_paper_assets/figures/figstyle.py`
- `code/06_paper_assets/figures/gen_funding_table.py`
- `code/06_paper_assets/figures/gen_lead_d_table.py`
- `code/06_paper_assets/figures/gen_leg_tables.py`
- `code/06_paper_assets/figures/gen_oos_tables.py`
- `code/06_paper_assets/figures/gen_pkg1_tables.py`
- `code/06_paper_assets/figures/gen_scale_tables.py`
- `code/06_paper_assets/figures/gen_tables_v4.py`

- `code/06_paper_assets/ledger_format.py`
