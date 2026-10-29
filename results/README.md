# Result files

CSV files at this level are byte-for-byte copies of the manuscript supplementary tables. Existing floating-point precision is retained. Names ending `_percent` store percent; differences with `_pp` store percentage points; per-unit raw metrics are fractions in [0,1].

| File | Contents |
| --- | --- |
| accuracy.csv | Six configurations: ten-category/three-seed means, seed SD and diagnostic support |
| efficiency.csv | Matched six-configuration timing and memory summary |
| paired_contrasts.csv | All 35 primary/descriptive/exploratory comparisons and intervals |
| per_category_ap.csv | Main-backbone category AP/changes and external-baseline category AP |
| lrsa_view_comparison.csv | LRSA G640/L640/GL640/G1280 metrics |
| historical_view_timing.csv | Separate four-view timing protocol; do not pool with efficiency.csv |
| external_baselines.csv | Official FPFH and Depth-iNet complete-method metrics |
| external_bank_metadata.csv | External baseline bank dimensions, counts and bytes |
| boundary_macro.csv | Boundary/interior/overlap recall and false-positive diagnostics |
| gt_components.csv | Native GT component-size support |
| detail/accuracy_by_unit.csv | 180 category/backbone/view/seed units; raw fraction metrics |
| detail/lrsa_four_view_by_unit.csv | 120 category/view/seed units, exported from hash-verified original receipts |
| detail/external_baselines_by_unit.csv | 60 category/method/seed units and actual bank counts/dimensions |
| detail/timing_by_block.csv | 360 category/backbone/view/process-block records; seconds/bytes |
| detail/offline_stage_wall_times.csv | 360 bank/calibration task wall times, including checks/load/audits |
| detail/gt_component_counts.csv | Per-image native component details |
| detail/fixed_cases.json | Fixed case indices and source-relative paths; no raw image redistribution |

Main P50/P95 are the mean of category/block percentiles; throughput is total images divided by cumulative elapsed time. Four-view historical percentiles pool observations under a different sample protocol. MB is 10^6 bytes; MiB is 2^20 bytes. `summarize.py` validates matrix completeness and recomputes pixel-AP macro means from all 180 rows.
