# Contributions and Research Design

[English](CONTRIBUTORS.md) | [한국어](CONTRIBUTORS_KR.md)

This is a collaborative research project by TimeSeries Team 1. **[ISOMER-K](https://github.com/ISOMER-K) (`kdh`) proposed the research topic and central idea and led the end-to-end study design.** Team members implemented the data extraction, preprocessing and feature engineering, statistical analyses, and modeling components.

## ISOMER-K · Research Conception and End-to-End Design

Designed the study from its initial research idea through data preparation, analysis, evaluation, and interpretation. This included framing the questions addressed by the FML motion–location study and the subsequent FMPT motion–pitch-type study, and connecting the research questions and experiments into a coherent investigation.

- **Research conception and problem formulation:** proposed the idea of studying the temporal structure of pitching motion and established the direction and central questions for FML and FMPT.
- **Overall study structure:** designed the connection between RQ1 trajectory and variability analysis, RQ2 association and pitch-type comparisons, and RQ3 prediction and input-representation comparisons.
- **Data-to-model workflow:** defined the interfaces between video and pose extraction, QC, event detection, normalization, feature construction, representation comparisons, statistical analysis, and model evaluation.
- **Experimental and evaluation design:** developed the shared principles for observation windows, real-time versus aligned representations, staged input comparisons, game-level splits, train-only fitting, and leakage prevention.
- **Coordination across components:** translated the research design into implementation tasks and deliverables, and specified the handoffs between preprocessing, feature engineering, analysis, and modeling.
- **Research documentation and communication:** documented design rationale and interpretation limits, developed result explanations, and organized the final execution and reproduction documentation.

## Team Implementation and Deliverables

| Contributor / source branch | Main contributions |
| --- | --- |
| **ISOMER-K / `kdh`** | **Research conception, central idea, and leadership of end-to-end study and experimental design**; analysis contracts, design rationale, team handoffs, result explanations, final repository structure, and execution/reproduction documentation |
| `cm` | Video and metadata extraction, split implementation, FML RQ3, FMPT RQ3 and follow-up experiments/results, and final-resplit preprocessing snapshots |
| `jihye` | FML RQ1/RQ2 and follow-up analyses; final FMPT RQ1/RQ2, context analysis, and alignment with the final splits |
| `yjh` | FML preprocessing; FMPT v11 preprocessing, feature engineering, quality experiments, and verification records |

## Code and Research Provenance

The [source manifest](docs/integration/source_files.csv) records source commits, paths, and file hashes. The [design and handoff archive](docs/planning/) preserves study-design records. The [integration record](docs/integration/README.md) documents the current execution structure and validation scope.
