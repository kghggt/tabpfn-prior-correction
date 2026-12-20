# Decision rules under train and deployment prevalence changes

Internal analysis plan, locked before external model evaluation on 2026-12-20. This is a local record, not a public preregistration. Earlier project analyses and the two initial pilot datasets informed design. No external scores were examined. All six primary tests below will be reported regardless of sign.

## Estimand and panels

Use the curated, nonrandom list in panel.csv. The 35 eligible development tasks overlap the earlier development pool of 414 records, and the 71 external tasks have new OpenML IDs relative to that pool. External means new to this project only. Pretraining exposure is unknown. No inference of chronological or domain generalization. Group by source (including NASA, the two college tables, the two norm generators and housing). Screen all candidates using protocol.py, report every exclusion. Keep first occurrence of identical predictor vectors irrespective of labels. Positive class is the less frequent class of each deduplicated task, fixed before splitting. Dataset metadata and counts determine eligibility, never performance.

Each of five seeds gives a stratified 70/30 split. Cap test rows by stratified subsampling at 600. Use paired contexts when the training fraction is at least 10% and we can obtain an exact 5% sample of at least 200 rows without replacement. Use the largest feasible multiple of 20 up to 800, with shared class-specific random orders. Natural and 5% arms have the same length, identical test cases and different class composition. Natural only on the remaining tasks. This manipulates both prior and evidence composition. To isolate evaluation prevalence, also hold scores fixed and vary only the relative weights of the two classes. No covariate- or concept-shift claim.

## Procedures fixed before scoring

Use four equal-data learners per cell, TabPFN v3 and TabICL v2 (four estimators each), standard logistic regression and LightGBM (150 trees, 15 leaves, rate .05). Fit transformations separately in every fold. Use stratified five-fold out-of-fold predictions (OOF) and a separate full-context fit for the external queries. The first validation fold is a genuine approximately 20% holdout. Do not use test labels for policy selection. All ties in class decisions go to class 0.

Source-only procedures: default threshold .5, training proportion (uniform correction), first-fold macro-F1, OOF macro-F1, OOF Youden J, and a diagnostic switch using OOF hard positive fraction divided by training positive fraction (<.34 selects uniform, else default). Optimize all distinct decision partitions including both extremes. Break score ties by closest cut to .5. The OOF switch is a new, fixed proxy inspired by the old diagnostic.

Unlabelled batch procedures: (i) adjust odds to the query mean probability (the untempered DistPFN formula), (ii) use the OOF score means by class to estimate query prevalence by soft moment matching. With means m1 and m0 use clip((mean(query)-m0)/(m1-m0),.01,.99), falling back to train prevalence if m1-m0 <= .01. Transport OOF class-conditional rates to this estimate. Evaluate both a binary switch between uniform and default, and a full search for the transported macro-F1 threshold. The switch uses default on ties. These are adaptations of existing quantification and decision techniques. Comparison to source-only strategies must disclose the extra batch access. Evaluate on the actual query batch. Do not feed a label-weighted query mean to a deployable policy.

## Primary family

Use only external paired tasks. For each model/seed let U, D, V and T denote test macro-F1 of uniform, default, OOF macro-F1 and transported OOF macro-F1. Average over seeds within task, average the two neural learners (N) and separately the two conventional learners (C), then average tasks within source. Compute paired contrasts per source and give sources equal weight.

1. N: U minus D at 5%.
2. N: U minus V at 5%.
3. N: U minus V at natural mix on exactly the same tasks.
4. N: the difference of (U minus V) between 5% and natural context.
5. N minus C: the difference of contrast 4 between learner groups.
6. N: T minus V at 5%.

Use two-sided paired random sign-flip tests of the mean under sign symmetry (100,000 draws, plus-one correction), Holm across all six at .05. Report unadjusted percentile 95% intervals from 10,000 paired source bootstraps with fixed RNG. Repeated seeds, checkpoint predictions, prevalence settings and rows do not increase the inferential sample size. Do not infer equivalence from nonsignificance. No silent omissions. With missing cells the report must be flagged incomplete. Do not tune on the external estimates.

## Secondary and falsification analyses

Report per-model results, including the natural-only subset, mean paired AUROC and average precision changes, Brier score and log loss, failures, and source-level losses. Test whether a forecast of uniform-minus-default beats the fidelity proxy for selecting which rule to use. Inspect sensitivity to derived binary tasks. On fixed 5% fits compute macro-F1 from test TPR/FPR at target prevalences .01, .02, .05, .10, .20, .35, .50. Use this only for explanation. Separate observed classification-rate collapse from mean probability. Report negative results. No automatic assertion of novelty, ICL specificity, successful selection, or acceptance.
