# Related work reading index

This is a non-exhaustive literature index for the public rank-completion README and the existing [November novelty audit](NOVELTY_AUDIT_2026-11-28.md). It lists established research areas; it is not a claim of novelty, a new experimental result, or a systematic review.

| Reference | Established topic |
|---|---|
| Sidney (1975), [Decomposition Algorithms for Single-Machine Sequencing with Precedence Relations and Deferral Costs](https://doi.org/10.1287/opre.23.2.283) | Precedence-constrained weighted sequencing. |
| Correa and Schulz (2005), [Single-Machine Scheduling with Precedence Constraints](https://doi.org/10.1287/moor.1050.0158) | Weighted completion-time optimization and decomposition. |
| Geman et al. (2004), [Classifying Gene Expression Profiles from Pairwise mRNA Comparisons](https://pmc.ncbi.nlm.nih.gov/articles/PMC1989150/) | Relative-expression single-sample classification. |
| Globerson and Roweis (2006), [Nightmare at Test Time: Robust Learning by Feature Deletion](https://doi.org/10.1145/1143844.1143889) | Learning under test-time feature deletion. |
| Chechik et al. (2008), [Max-margin Classification of Data with Absent Features](https://www.jmlr.org/beta/papers/v9/chechik08a.html) | Classification with structurally absent features. |
| Parrish et al. (2013), [Classifying With Confidence From Incomplete Information](https://www.jmlr.org/beta/papers/v14/parrish13a.html) | Confidence and incomplete test information. |
| [Test set bias affects reproducibility of gene signatures](https://doi.org/10.1093/bioinformatics/btv157) (2015) | Rank-preserving single-sample genomic prediction. |
| Fahandar et al. (2017), [Statistical Inference for Incomplete Ranking Data](https://proceedings.mlr.press/v70/fahandar17a.html) | Statistical inference with incomplete rankings. |
| Foroutan et al. (2018), [Single sample scoring of molecular phenotypes](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219008/) | Rank-based single-sample signature scores. |
| Khosravi et al. (2019), [What to Expect of Classifiers?](https://www.ijcai.org/Proceedings/2019/377) | Expected logistic predictions under missing features. |
| Bian et al. (2024), [Naive Bayes Classifiers over Missing Data](https://proceedings.mlr.press/v235/bian24b.html) | Certification under incomplete training datasets. |
| Reyero Lobo et al. (2025), [A primer on linear classification with missing data](https://proceedings.mlr.press/v258/lobo25a.html) | Statistical learning with imputation and pattern-specific classifiers. |
| Song et al. (2025), [Rank-based learning](https://doi.org/10.1093/bib/bbaf666) | Omics classification using relative feature rankings with missing data. |
| [Benchmarking single-sample gene set scoring methods for application in precision medicine](https://doi.org/10.1093/bib/bbaf684) (2025) | Comparative evaluation including missing genes. |

## Scope distinctions

Rank-based classifiers, missing-feature learning, and precedence-constrained scheduling are established topics. Distribution-dependent expected predictions, statistical risk bounds and worst-case invariance of an existing prediction address different questions. A rank-based representation does not guarantee biological generalization across assays. A decision certificate is not a confidence interval for accuracy. Compare assumptions, objective functions, treatment of ties, and whether a method changes the trained model before claiming any difference.

This index is based on publication pages and abstracts; it is a starting point for full-text review. No code, model, data or scientific outcome has been changed.
