# Model Promotion: model_v2

## Active Model

- Model version: model_v2
- Preset: model_v2_optimized_preset
- Dataset: dataset_v1
- Split: grouped_v1
- Algorithm: RBF SVM

## Hyperparameters

- kernel: rbf
- C: 10.0
- gamma: 0.01
- class_weight: balanced

## Final Evaluation

- Accuracy: 0.7649
- Precision: 0.3491
- Recall: 0.8605
- F1-score: 0.4966

## Promotion Decision

- Status: Approved
- Date: 2026-12-26
- Acceptance policy: candidate_acceptance_v1

## Justification

The optimized model was selected following nested grouped
cross-validation and final held-out evaluation.

It demonstrated improved positive-class recall and F1-score
compared with the historical baseline.

The model was approved for initial deployment despite lower
overall accuracy and precision.

## Artifact Integrity

SHA-256:
2395820a4e0e534e1a6d5ebb28d44113ee2dc288bb2ca804b7a275a0a5e2e60c