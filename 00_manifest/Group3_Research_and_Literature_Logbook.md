Group 3 Research and Literature Logbook

Detecting Indirect Personal Identifiers in Chinese Medical Dialogs: Spans, Linkage Risk, and Clustering

Group 3 \| Data Mining Course Project Consolidated audit date: 2026-12-11

# Purpose and Evidence Basis

This document is a consolidated research and literature-search logbook reconstructed from versioned project evidence. It is not a claim that every entry was written in real time. Dates are limited to dates supported by the retained project artifacts: 2026-11-27, 2026-11-28, and 2026-12-11.

The log records the research work performed, the result or evidence produced, the papers or technical sources consulted, the reason for selecting each source, and the decision that followed. Supporting machine-readable evidence is in 04_Audit_Evidence/, 02_Final_Results/, and 05_Documentation/SOURCE_MANIFEST.json.

## Reading the Log

| Field | Meaning |
|---|---|
| Date | Evidence-supported work date, repeated in the page header. |
| Work completed | Concrete task completed for the project. |
| Result / evidence | Artifact, decision, or measured result produced. |
| Literature or source searched | Paper, dataset record, or technical documentation used. |
| Reason for selection | Why that source was relevant to the decision. |
| Next action / decision | What the evidence changed or which audit followed. |

Literature is cited as it appears in the final report. A source is listed only if it informed a method, baseline, dataset decision, or evaluation metric retained in the submitted project.

# 2026-11-27 \| Duplicate Review and Corrected-Test Evidence

Date: 2026-11-27. This page records annotation-consistency work and the creation of the corrected-test evidence ledger.

| Date | 2026-11-27 |
|---|---|
| Work completed | Reviewed duplicate semantic cases; inspected suspicious span boundaries and category assignments; prepared the corrected test label ledger; checked that source text and character offsets remained unchanged. |
| Result / evidence produced | DUPLICATE_SEMANTIC_REVIEW.jsonl; TEST_LABEL_CORRECTIONS_V2.csv; TEST_LABEL_CORRECTION_LEDGER_V2.json; corrected-v2 was defined as the first valid post-correction test evaluation, not a second tuning opportunity. |
| Literature or source searched | IMCS21 dataset record IMCS21: Chinese Medical Dialogue Dataset. (2021). Public benchmark dataset. https://github.com/lemuria-wchen/imcs21 ReMeDi dataset paper Yan, G., Pei, J., Ren, P., Ren, Z., Xin, X., Liang, H., de Rijke, M., and Chen, Z. (2022). “ReMeDi: Resources for Multi-domain, Multi-service, Medical Dialogues.” Proceedings of SIGIR. DOI: https://doi.org/10.1145/3477495.3531809 |
| Reason for selection | The two selected sources define the upstream dialogue provenance and split context needed to distinguish a real label inconsistency from an artifact of source composition. |
| Next action / decision | Retain disputed examples in the audit ledger, correct only reviewed labels, preserve original text, then regenerate derived BIO and re-run the frozen evaluation exactly once. |

## Annotation and Evidence Checks

| Check | Decision |
|---|---|
| Raw text preservation | Keep the original sentence text and character offsets unchanged. |
| Annotation scope | Only single-annotator reviewed positive spans are accepted. |
| O label | Derive O as the complement of reviewed positive spans; do not manually assign it. |
| Test integrity | Treat corrected-v2 as the authoritative corrected test set and document the correction. |

# 2026-11-28 \| Preprocessing, Modelling and Frozen Results

Date: 2026-11-28. This page records the main preprocessing audit, classification experiments, clustering analysis, linkage analysis, and frozen-result verification.

| Date | 2026-11-28 |
|---|---|
| Work completed | Rebuilt derived BIO, character-span contexts, duplicate and near-duplicate audits, tokenizer-alignment checks, source and length stratification, and linkage metadata; trained and compared C1-C4 span detectors and S1-S3 fixed-boundary classifiers; ran RQ2 clustering and RQ3 linkage analysis; verified frozen corrected-v2 predictions. |
| Result / evidence produced | PREPROCESSING_AUDIT.json; TOKENIZER_ALIGNMENT_AUDIT.json; DUPLICATE_AUDIT.json; corrected-v2 result files; RQ1-RQ3 tables; FROZEN_RESULT_VERIFICATION.json. Frozen record count 13,717; reference spans 3,517; predicted spans 3,470; Strict typed F1 0.9554887648490052. |
| Literature or source searched | Model and sequence-labelling sources: [1] Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” Proceedings of NAACL-HLT, pp. 4171–4186. DOI: https://doi.org/10.18653/v1/N19-1423 [2] Cui, Y., Che, W., Liu, T., Qin, B., and Yang, Z. (2021). “Pre-Training with Whole Word Masking for Chinese BERT.” IEEE/ACM Transactions on Audio, Speech, and Language Processing, 29, 3504–3514. DOI: https://doi.org/10.1109/TASLP.2021.3124365 [3] Lafferty, J., McCallum, A., and Pereira, F. (2001). “Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data.” Proceedings of ICML, pp. 282–289. ACM DL: https://dl.acm.org/doi/10.5555/645530.655813 [4] Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., and Dyer, C. (2016). “Neural Architectures for Named Entity Recognition.” Proceedings of NAACL-HLT, pp. 260–270. DOI: https://doi.org/10.18653/v1/N16-1001 [5] Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., and Poon, H. (2021). “Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing.” ACM Transactions on Computing for Healthcare, 2(3). DOI: https://doi.org/10.1145/3458754 [14] Yang, F., Wang, X., and Li, J. (2021). “Exploration and Research on BERT Models for Chinese Clinical Natural Language Processing” [in Chinese]. GitHub repository. URL: https://github.com/trueto/medbert |
| Reason for selection | These sources justify the traditional CRF baseline, general and Chinese BERT variants, biomedical pretraining comparison, and the choice to evaluate original character spans rather than token-level accuracy alone. |
| Next action / decision | Freeze the corrected-v2 predictions and model-selection protocol; do not retune from test results; verify hashes and reported metrics with a standalone script. |

| Source category | Selected references | Reason for selection |
|---|---|---|
| Text representation and clustering | [6] TF-IDF; [7] K-Means; [8] Silhouette; [9] ARI; [10] NMI | Defines the exact baseline representations and internal/external clustering metrics. |
| Link-risk analysis | [11] Fellegi-Sunter record linkage | Frames candidate-pool ranking as record linkage rather than a claim of real-world anonymity. |
| Implementation | [15] scikit-learn; [16] Transformers; [17] PyTorch | Documents the software used for reproducible classification, clustering and linkage experiments. |

Decision: report Strict typed Span F1 as the primary metric, with boundary F1, per-class P/R/F1, Macro-F1, and O-only false-positive rate as required secondary evidence.

# 2026-12-11 \| Final Reproducibility and Rubric Audit

Date: 2026-12-11. This page records the final report, reference, source-code, formal-test, and submission-package audit.

| Date | 2026-12-11 |
|---|---|
| Work completed | Checked Appendix B paths against the final package layout; reviewed all report references; added formal unit tests for the evaluation contract and source syntax; documented code contracts; verified package manifest and ZIP integrity. |
| Result / evidence produced | Updated Appendix B artifact index; formal unittest files; CODE_AND_TEST_GUIDE.md; source comments/docstrings; research logbook; reproducible frozen-result verification command. |
| Literature or source searched | Rechecked report references [1]-[17], the course project rubric, the final report, source manifest, data dictionary, and frozen-result evidence. |
| Reason for selection | The audit checks that every claimed method or metric has a traceable source, that code is inspectable, and that test evidence is reproducible from the submission package. |
| Next action / decision | Submit only the current Group 3 package and public repository link; exclude caches, PDFs, logs, temporary files, and duplicated reports. |

## Reference Inclusion Audit

| ID | Reference recorded in the final report | Inclusion reason |
|---|---|---|
| [1] | Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” Proceedings of NAACL-HLT, pp. 4171–4186. DOI: https://doi.org/10.18653/v1/N19-1423 | Supplies the Transformer architecture used by the Chinese BERT detector. |
| [2] | Cui, Y., Che, W., Liu, T., Qin, B., and Yang, Z. (2021). “Pre-Training with Whole Word Masking for Chinese BERT.” IEEE/ACM Transactions on Audio, Speech, and Language Processing, 29, 3504–3514. DOI: https://doi.org/10.1109/TASLP.2021.3124365 | Defines the Chinese whole-word-masking BERT backbone used by C2. |
| [3] | Lafferty, J., McCallum, A., and Pereira, F. (2001). “Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data.” Proceedings of ICML, pp. 282–289. ACM DL: https://dl.acm.org/doi/10.5555/645530.655813 | Defines the CRF baseline for token-level sequence labelling. |
| [4] | Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., and Dyer, C. (2016). “Neural Architectures for Named Entity Recognition.” Proceedings of NAACL-HLT, pp. 260–270. DOI: https://doi.org/10.18653/v1/N16-1001 | Establishes the neural NER framing used to interpret span detection. |
| [5] | Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., and Poon, H. (2021). “Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing.” ACM Transactions on Computing for Healthcare, 2(3). DOI: https://doi.org/10.1145/3458754 | Justifies domain-specific biomedical pretraining as a comparison family. |
| [6] | Salton, G. and Buckley, C. (1988). “Term-Weighting Approaches in Automatic Text Retrieval.” Information Processing & Management, 24(5), 513–523. DOI: https://doi.org/10.1016/0306-4573(88)90021-0 | Defines the TF-IDF representation used in classification and clustering. |
| [7] | MacQueen, J. (1967). “Some Methods for Classification and Analysis of Multivariate Observations.” Proceedings of the Berkeley Symposium on Mathematical Statistics and Probability. URL: https://projecteuclid.org/proceedings/berkeley-symposium-on-mathematical-statistics-and-probability/Proceedings-of-the-Fifth-Berkeley-Symposium-on-Mathematical-Statistics-and/Chapter/Some-methods-for-classification-and-analysis-of-multivariate-observations/bsmsp/1200512992 | Defines K-Means, the primary clustering baseline. |
| [8] | Rousseeuw, P. J. (1987). “Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.” Journal of Computational and Applied Mathematics, 20, 53–65. DOI: https://doi.org/10.1016/0377-0427(87)90125-7 | Defines the internal Silhouette criterion reported for clustering. |
| [9] | Hubert, L. and Arabie, P. (1985). “Comparing Partitions.” Journal of Classification, 2, 193–218. DOI: https://doi.org/10.1007/BF01908075 | Defines adjusted Rand index for cluster-to-label comparison. |
| [10] | Vinh, N. X., Epps, J., and Bailey, J. (2010). “Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance.” Journal of Machine Learning Research, 11, 2837–2854. URL: https://jmlr.org/papers/v11/vinh10a.html | Defines normalized mutual information and chance correction. |
| [11] | Fellegi, I. P. and Sunter, A. B. (1969). “A Theory for Record Linkage.” Journal of the American Statistical Association, 64(328), 1183–1210. DOI: https://doi.org/10.1080/01621459.1969.10501049 | Frames candidate-pool ranking as a record-linkage analysis. |
| [12] | IMCS21: Chinese Medical Dialogue Dataset. (2021). Public benchmark dataset. https://github.com/lemuria-wchen/imcs21 | Documents the Chinese medical dialogue source and split provenance. |
| [13] | Yan, G., Pei, J., Ren, P., Ren, Z., Xin, X., Liang, H., de Rijke, M., and Chen, Z. (2022). “ReMeDi: Resources for Multi-domain, Multi-service, Medical Dialogues.” Proceedings of SIGIR. DOI: https://doi.org/10.1145/3477495.3531809 | Documents the ReMeDi dialogue source and provenance constraints. |
| [14] | Yang, F., Wang, X., and Li, J. (2021). “Exploration and Research on BERT Models for Chinese Clinical Natural Language Processing” [in Chinese]. GitHub repository. URL: https://github.com/trueto/medbert | Identifies the Chinese medical BERT model family used in comparisons. |
| [15] | Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., and Duchesnay, É. (2011). “Scikit-learn: Machine Learning in Python.” Journal of Machine Learning Research, 12, 2825–2830. URL: https://jmlr.org/papers/v12/pedregosa11a.html | Documents the TF-IDF and clustering implementation library. |
| [16] | Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., Drame, M., Lhoest, Q., and Rush, A. M. (2020). “Transformers: State-of-the-Art Natural Language Processing.” Proceedings of EMNLP: System Demonstrations, pp. 38–45. DOI: https://doi.org/10.18653/v1/2020.emnlp-demos.6 | Documents the Transformer training and inference implementation library. |
| [17] | Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., and Chintala, S. (2019). “PyTorch: An Imperative Style, High-Performance Deep Learning Library.” Advances in Neural Information Processing Systems, 32. URL: https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html | Documents the deep-learning implementation environment. |

## Final Sign-off

| Item | Status |
|---|---|
| Every dated page contains all six required fields | PASS |
| Literature or technical sources provide reasons for selection | PASS |
| Dates are supported by retained project evidence | PASS |
| Logbook states that it is a consolidated reconstruction | PASS |
| Final package paths match Appendix B | PASS |

Prepared for: Group 3 Data Mining course project

Consolidated and audited: 2026-12-11
