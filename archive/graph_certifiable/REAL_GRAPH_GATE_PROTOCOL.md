# Real-data graph-structure feasibility gate

Status: proposed protocol, synthetic smoke test passed; no real expression values analyzed. This is an exploratory development experiment, not novelty proof or independent validation.

## Run

Use the existing audited local data prerequisites from Stage 21. From repository root:

```sh
python research/graph_certifiable/real_graph_gate.py --self-test
python research/graph_certifiable/real_graph_gate.py --run --output real_graph_gate.json
```

The source loader requires the historical 36 x 19,712 matrix, GEO sample metadata, and associated stage prerequisites. It is not sufficient merely to clone the repository. Output is append-only (new filename required). Smoke test: 24 fold/model fits and 2,592 mask predictions on an artificial 36 x 40 matrix completed; these checks are not independent observations or biological results.

## Frozen development design

Four LOCO folds, binary DTP versus Control and Acute, with separate state counts. Training-only 24 genes selected on absolute mean rank effect across training lines and both contrasts. Both graph variants share these genes and masks. Mean graph uses absolute mean pairwise effect; stable graph uses the smallest sign-consistent effect (zero for inconsistent pairs) and a fixed 0.25 multiplicative bonus per newly mixed vertex. Tree restriction keeps the exact separation oracle tractable; zero-strength edges may complete the spanning tree. This greedy heuristic is neither a globally optimal graph learner nor established novelty. Both graphs use three matched learning recipes: clean hinge ERM, independent box robust hinge, exact DP robust hinge; rho=0.5, lambda=0.025, three random 6-gene training masks and 12 random test masks per sample. Positive rows and identical masks repeated once for class-balanced hinge. This is weighting, not an increase in sample size. Stable lexical gene-ID tie breaking defines the order; ties and cross-platform effects need separate sensitivity work. All six variants evaluated with the same exact finite-precision oracle.

Record per-fold full-data BA and AUC, coverage, selective error, correct coverage, state counts, learned mixed vertices, fraction where both box bounds are tight, graph and weights, and individual masked predictions. No target test fitting. All four folds were historically inspected. Repeated masks are correlated stress tests, not independent experimental units.

## Exploratory stop rule

Compare stable-DP to stable-Box and mean-DP separately. Continue only if the stable-DP model has (i) >= 0.05 absolute mean correct-coverage gain over BOTH comparisons, (ii) mean full-data BA no more than 0.05 below either, (iii) nonzero acceptance of DTP in every held-out line, (iv) mean selective error no higher than either (undefined risk fails), and (v) positive correct-coverage differences against both in at least three of four folds. These thresholds are provisional research choices, not statistical significance. If not satisfied, stop this particular heuristic, report negative results, and avoid tuning on these folds. If satisfied, review the entire hypothesis on truly untouched eligible data with matched missingness and validated labels. A separate ablation would be needed to isolate the mixed-vertex bonus from the consistency scoring.

## Dataset access audit

- GSE193258, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258 : 60 RNA-seq profiles, biological triplicates, four lines. Source file GSE193258_RNAseq_log2TPM_abundance.tsv.gz (8 MB). 24h Acute and 21d DTP remain exposure-time confounded. Direct FTP and NCBI download failed in execution environment; no matrix acquired.
- GSE255958: historically examined; no independent validation.
- GSE275199, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275199 : PC9 days 4 and 11 osimertinib, untreated controls; samples hashed and pooled into one run. Not independent cells or a verified Acute/DTP benchmark.
- GSE302284: candidate, reported in https://pmc.ncbi.nlm.nih.gov/articles/PMC12374242/ ; verify sample-level groups, biological replicates, and whether relevant processed matrices are public.
- Tahoe-100M https://huggingface.co/datasets/tahoebio/Tahoe-100M : candidate large perturbation atlas. Audit metadata and exposure before using; do not relabel early exposure as DTP.

No change to main or manuscript. No assertion of biological performance, method superiority, or novelty. 
