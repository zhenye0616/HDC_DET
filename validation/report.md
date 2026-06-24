# Validation gate report

- targets: 8 (missed/unsegmented: 0)
- AUC (target vs distractor): 1.0000
- current thresholds: strict 0.78, loose 0.48
- operational recall: strict 0.500, loose 1.000
- distractor FPR by band: strict 0.000, loose 0.000
- recommended: strict 0.436 (by target-FPR), loose 0.678 (by target-recall), Youden-J 0.678
- WARNING: recommended strict (0.436) < loose (0.678): the target-FPR and target-recall criteria are each satisfied independently and do not jointly enforce strict >= loose (here the FPR criterion is met well below the recall criterion). Reported as-computed, NOT reordered; if both bands are wanted, pick a strict cutoff >= the loose cutoff.

## Systematic false positives (0)
