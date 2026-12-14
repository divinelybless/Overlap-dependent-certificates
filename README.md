# Overlap-dependent certificates for intervention selection in finite-horizon opinion dynamics

Journal of Applied Mathematics and Computing

Dorcas Attuabea Addo, Richard Kena Boadi, Richard Kwame Ansah, and Louis Osei

Corresponding author: Dorcas Attuabea Addo, Department of Mathematics Education,
University of Education, Winneba, Ghana (daaddo@uew.edu.gh).

## Repository contents

- [Supplementary article (Online Resource 1)](supplement/ESM_1.pdf) contains the extended analysis, benchmarks, and tables.
- [`data/`](data) contains the input graph files.
- [`results/`](results) contains the archived benchmarks, interval audits, and generated table rows.
- The Python scripts in the repository root regenerate or verify these records.

## Reproducibility (Online Resource 2)

To check the archived witnesses and regenerate the ablation and operating-range tables, run the commands below from the repository root.

    python -m pip install -r requirements.txt
    python verify_one_step_witnesses.py
    python render_ablation_tables.py
    python operating_summary.py

The verification benchmark was reproduced with Python 3.12.16. Run the following commands from the repository root.

    python -m pip install -r requirements.txt
    python reproduce.py
    python decision_experiments.py
    python referee_experiments.py
    python verification_benchmark.py
    python verify_one_step_witnesses.py
    python four_set_benchmark.py
    python hybrid_benchmark.py
    python overlap_ablation.py
    python render_ablation_tables.py
    python robust_certificate.py
    python regime_summary.py
    python operating_summary.py

The first script rebuilds the earlier experiment records from the bundled network data and prints a historical ideal-circuit check. The second script rebuilds the revised results and strength_grid.pdf. All random generators use fixed seeds. The optional find_tie.py repeats the exploratory search that produced the controlled near-tie diagnostic. MILP timings vary across machines.

| Manuscript results | Interval regeneration and audit records |
| --- | --- |
| Toy orderings and positive nominal gap tests in the toy, random-network, and karate-club cases | reproduce.py regenerates interval_certificates.json, experiments.csv, and the ranks CSVs. |
| Strength grid, mixed-integer branch margins, near-tie and signed-coupling diagnostics | decision_experiments.py regenerates decision_margins.json, large_milp_*.json, and diagnostics.json. |
| Gap-to-radius figure, support-aware and selective verification, and structured example | referee_experiments.py regenerates gap_radius_grid.csv, one_step_audit.json, and structured_case.json. |
| Timed interval comparisons, greedy loss enclosures, and worked witnesses | verification_benchmark.py regenerates one_step_costs.csv, greedy_losses.json, and one_step_witnesses.json. verify_one_step_witnesses.py checks signs and coverage from the exact dyadic endpoints. |
| Paired budget-four comparison | four_set_benchmark.py regenerates four_set_benchmark.csv, four_set_audit.json, and four_set_environment.json. It checks every surrogate enclosure against an independently evaluated interval score after both timed phases. |
| Paired-horizon selective verification | hybrid_benchmark.py regenerates hybrid_benchmark.csv, hybrid_audit.json and hybrid_environment.json. Its margin checks use 50-digit outward interval arithmetic. The JSON records every direct call made after the nominal test and the exact dyadic endpoints of the reported margins. |
| Residual-difference ablation | overlap_ablation.py generates overlap_ablation.csv, overlap_ablation_audit.json and overlap_ablation_environment.json. render_ablation_tables.py checks the archived dyadic endpoint signs and regenerates both LaTeX tables from those records and writes ablation_models.json with exact rational model inputs and zero-based ordered candidate pairs. |
| Stability under shared model uncertainty | robust_certificate.py regenerates robust_one_step_audit.json, robust_milp.json, and robust_structured.json. |
| Pass counts by relative strength | regime_summary.py checks the 492 grid flags against exact dyadic endpoints in decision_margins.json and aggregates the 486 five-community cases into regime_summary.csv and regime_summary_rows.tex. |

The budget-four benchmark used Python 3.12.16 on x86-64 Linux (kernel 6.18.64, glibc 2.41) with 50-digit interval precision. It timed each method once per case, alternating method order, with numerical thread pools limited to one thread. The run records do not identify the processor model or core allocation. The paired runtime statistic uses direct_seconds divided by quadratic_seconds for each of the 24 cases in results/four_set_benchmark.csv. The median ratio is 3.32, with observed range 2.96 to 3.57.

The paired-horizon benchmark ran on an AMD EPYC 9V74 host. Its metadata records the operating system, numerical precision, seed, and thread-pool limit. A ratio above one favours selective verification. Training evaluations are charged even when direct checks exhaust the feasible slice.

The interval records support the certified claims. Exploratory scoring uses floating-point arithmetic. Measured timings depend on the hardware and software environment.

Run operating_summary.py against the archived benchmark CSV and rational model records to regenerate the operating-range and break-even table rows. The script does not rerun the timed experiments.

## Archive at a glance

- Model inputs: results/ablation_models.json records the seed, zero-based graph ID, rational A0, x0, h, weights, damping and ordered candidate pairs.
- Per-run metrics: results/overlap_ablation.csv and results/hybrid_benchmark.csv record the model settings, method, interval evaluation counts, certification flags and timings.
- Verification witnesses: the matching audit JSON files retain the initial proposal, selected set, direct-evaluation sequence and exact dyadic margin endpoints. A dyadic tuple [sign, mantissa, exponent, bitcount] represents (-1)^sign times mantissa times 2^exponent.
- Threshold checks: render_ablation_tables.py regenerates results/overlap_threshold_audit.json by comparing the archived exact nominal margin endpoints and ordered evaluation traces. This check does not rerun the timed benchmark.
- Environment: the benchmark environment JSON files record the software stack, seeds and timing protocol.

## Data provenance

The unweighted edge list and the faction labels in data/ are extracted from the karate_club_graph() definition in NetworkX 3.4.2. The graph has 34 vertices and 78 edges. The CSVs use the library's zero-based vertex IDs. The manuscript and script define the experimental grouping, synthetic initial opinions, fixed fields and coupling changes.

- Wayne W. Zachary, *An Information Flow Model for Conflict and Fission in Small Groups*, Journal of Anthropological Research 33(4), 452–473 (1977). https://doi.org/10.1086/jar.33.4.3629752
- NetworkX 3.4.2 source for the data. https://github.com/networkx/networkx/blob/networkx-3.4.2/networkx/generators/social.py

## Numerical records

- results/experiments.csv gives one row per configuration. A positive certificate flag requires an interval-verified lower gap greater than twice the corresponding upper radius. A zero records the absence of a reported positive certificate. A floating-point screen identifies candidate gaps for interval verification. The residuals and heuristic regrets are computed by double-precision evaluation and enumeration. Candidate IDs are one-based.
- results/interval_certificates.json contains the exact interval endpoint encoding for every reported positive gap test, plus the full objective enclosures and verified true optimum for the two diagnostic examples and three contact-network cases. Each dyadic endpoint record is [sign, mantissa, exponent, bitcount], with value (-1)^sign × mantissa × 2^exponent. The decimal strings are provided for readability.
- results/ranks_0.001.csv and results/ranks_0.9.csv give the complete diagnostic orderings by both the model and surrogate objectives.

- results/strength_sweep.csv and results/decision_margins.json give all interval-tested grid margins. A positive lower margin is the recorded certificate. The case identifiers hold the model family, baseline scale, horizon, budget, and intervention strength.
- results/matched_budgets.csv and results/matched_summary.csv give the paired benchmark outcomes, model-call counts, and marginal Wilson intervals.
- results/large_milp_*.json give both solver records and independent interval bounds for the candidate and competing gaps. MILP solver tolerances do not enter the proof check. The independently certified decision uses the interval branch lower bounds.
- results/diagnostics.json includes interval enclosures for the near-tie, signed-coupling, and budgeted influence diagnostics.

The referee_experiments.py script reproduces the one-step support-aware tests, heuristic verification, cubic comparisons, and the structured exact-quadratic case. The gap-versus-radius figure and its data are rebuilt from the archived strength grid. New result files are one_step_ensemble.csv, one_step_audit.json, structured_case.json, and gap_radius_grid.csv under results/. Interval comparisons use mpmath.iv at 50 decimal digits. The cubic hit and residual columns use double-precision enumeration.

## Verification cost and checkable witnesses

- results/one_step_costs.csv gives the paired timing data at 50 decimal digits of interval precision for 32 graphs at three strengths. Each graph–strength case was timed once per method, with alternating order. Times include the phases named in the table and exclude the separate floating-point scoring experiments. The benchmark reuses the existing full-model interval evaluator for both workflows. The separate metadata file records the runtime environment. Wall-clock times depend on the machine and implementation.
- results/greedy_losses.json contains interval-verified losses for the two greedy misses. Graph indices are zero-based and intervention IDs are one-based.
- results/one_step_witnesses.json contains a certified case and an inconclusive case at strength 0.15, with the candidate upper endpoint, its quadratic score and radius, and all 119 competitor lower endpoints with their scores and radii. The weakest competitor is the one with the smallest lower endpoint. Both records use surrogate bounds, with no direct score substituted. The independent standard-library checker verifies the endpoint arithmetic, coverage of all competing triples, and the sign of each comparison using the dyadic encoding above. It takes the archived interval enclosures as input. Run verification_benchmark.py to recompute those enclosures from the model.

## Decision stability under model uncertainty

The script robust_certificate.py reuses the 32 nominal graph designs and tests a shared norm uncertainty set for the baseline matrix, field, and initial opinions. It outputs the 96 graph–strength rows, grouped competitor-gap enclosures, and dyadic search lower bounds in results/robust_one_step.csv and results/robust_one_step_audit.json. The results/robust_milp.json and results/robust_structured.json records give the multistep and structured transfers, respectively. The script uses mpmath.iv with 50 decimal digits and takes the nominal verification files from the preceding steps as inputs. “Radius lower” denotes a verified passing uncertainty radius, not the maximum actual stable radius. Distances in the audit are exact rational strings.
