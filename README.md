# Theoretical limits of current-driven skyrmion depinning

| Figure | Script | Function |
|---|---|---|
| Fig. 1 | `Fig1/fig1.py` | Plot the pinning potential and dc-driven dynamics. |
| Fig. 1 | `Fig1/potential/recovered/Rd30_energy.jl` | Calculate magnetic energy along a current-driven trajectory. |
| Fig. 1 | `Fig1/potential/recovered/Rd30_energy_coarse.jl` | Calculate magnetic energy with coarse time sampling. |
| Fig. 1 | `Fig1/potential/recovered/fit_potential.py` | Fit the radial pinning potential. |
| Fig. 1 | `Fig1/potential/refit_dynamic_potential.py` | Fit the effective potential from trajectory data. |
| Fig. 2 | `Fig2/fig2.py` | Plot single-axis depinning results. |
| Fig. 2 | `Fig2/simulation/LLG_Fig2_X.jl` | Simulate single-axis current-driven motion. |
| Fig. 2 | `Fig2/simulation/LLG_240nm_Rd30_X_alpha_scan_original.jl` | Simulate single-axis escape for different damping parameters. |
| Fig. 2 | `Fig2/simulation/LLG_200nm_Rd30_X_120_to_097_inner_outer.jl` | Simulate single-axis pinned periodic orbits from inner and outer initial conditions. |
| Fig. 3 | `Fig3/fig3.py` | Plot two-axis depinning results. |
| Fig. 3 | `Fig3/simulation/LLG_Fig3_XY.jl` | Simulate two-axis current-driven motion. |
| Fig. 3 | `Fig3/simulation/LLG_240nm_Rd30_XY_alpha_scan_reconstructed.jl` | Rerun the two-axis escape sweep. |
| Fig. 3 | `Fig3/simulation/subcritical/LLG_XY_097_all7_240nm_reconstructed.jl` | Rerun the two-axis pinning sweep. |
| Fig. 3 | `Fig3/simulation/subcritical/LLG_XY_subcritical_inner_outer_resume7.jl` | Resume the two-axis pinning sweep. |
| Fig. 3 | `Fig3/simulation/subcritical/LLG_XY_subcritical_inner_outer_v2.jl` | Simulate two-axis inner/outer trajectories. |
| Fig. 3 | `Fig3/simulation/subcritical/LLG_XY_097_200nm_fast_resume.jl` | Resume two-axis pinning tests using a 200 nm film. |
| Fig. 3 | `Fig3/simulation/legacy/Rd30_XY_alpha_scan_103.jl` | Two-axis escape sweep for a 400 × 600 nm film. |
| Fig. 3 | `Fig3/simulation/legacy/Rd30_XY_threshold_scan_fast_240.jl` | Two-axis threshold test at a single damping parameter. |
| Figs. 2–3 | `shared/theory/compare.py` | Calculate trajectories from the Thiele equation. |
| Figs. 2–3 | `verify_thresholds.py` | Check threshold currents and paired orbit convergence. |
| Supplemental | `Supplemental/eta/Rd30_feedback_two_alpha_240.jl` | Generate the dissipative-parameter calibration trajectory. |
| Supplemental | `Supplemental/eta/LLG_feedback_dynamic_eta_extended.jl` | Calculate the dissipative tensor during motion. |
| Supplemental | `Supplemental/eta/fit_eta.py` | Fit the effective dissipative parameter. |
| Supplemental | `Supplemental/eta/check_tensor.py` | Calculate dissipative tensor statistics. |
| Supplemental | `Supplemental/eta/legacy/comparison/compare.py` | Compare Thiele and LLG trajectories. |
