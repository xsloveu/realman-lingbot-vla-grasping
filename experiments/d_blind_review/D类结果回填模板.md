# R2.15 结果回填模板

完成 145 段盲评和 κ 统计后，将下列占位符替换为 `kappa_summary.csv` 和 `disagreements.csv` 中的实际结果。

## 一、补充材料 Section S2 替换段

> The first-round labels were reviewed independently by a second rater who had not participated in the original review. The 145 logged trials were randomized with a fixed seed, renamed with blind identifiers, and presented without model version, batch, or tabletop labels. The rater assigned the seven categories of Table S3 and the reach level from the full video. The same reach boundaries were used for both tabletops: over the block at no more than one block length, beside the block at more than one and no more than two block lengths, and far from the block at more than two block lengths. Agreement was [N_CLASS_AGREE]/145 for the failure category (Cohen kappa = [KAPPA_CLASS], 95% bootstrap interval [CLASS_CI_LOW, CLASS_CI_HIGH]) and [N_REACH_AGREE]/145 for the reach level (Cohen kappa = [KAPPA_REACH], 95% bootstrap interval [REACH_CI_LOW, REACH_CI_HIGH]). The [N_DISAGREE] category disagreements were reviewed jointly, and the adjudicated labels are listed in Table S34.

## 二、补充表 Table S34

Caption:

> Table S34. Inter-rater agreement for the independent blind review of the 145 logged trials.

| Judgment | Agreements | Total | Observed agreement | Cohen kappa | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Success versus failure | [N_RESULT_AGREE] | 145 | [RESULT_ACC] | [KAPPA_RESULT] | [RESULT_CI] |
| Failure category (7 classes) | [N_CLASS_AGREE] | 145 | [CLASS_ACC] | [KAPPA_CLASS] | [CLASS_CI] |
| Reach level (3 classes) | [N_REACH_AGREE] | 145 | [REACH_ACC] | [KAPPA_REACH] | [REACH_CI] |

Note:

> The second rater completed the review without access to model version, batch, tabletop identity, or first-round labels. Videos were randomized with a fixed seed. The reach boundary was one block length between over and beside the block and two block lengths between beside and far from the block for both tabletops. Disagreements were adjudicated after both rating sets were locked.

## 三、回复审稿人 R2.15

> We thank the reviewer for identifying the limitation of the original video review. We have now completed an independent blind review of all 145 logged trials: the 104 main-batch trials and the 41 V2-105/30 trials. A second rater who had not participated in the first review received randomized videos identified only by blind codes. Model version, batch, tabletop identity, and first-round labels were hidden. The rater assigned the seven outcome categories in Supplementary Table S3 and the three reach levels from the full video. Both tabletops used the same reach boundary: over the block at no more than one block length, beside the block at more than one and no more than two block lengths, and far from the block at more than two block lengths. Agreement was [N_CLASS_AGREE]/145 for outcome category (Cohen kappa = [KAPPA_CLASS], 95% CI [CLASS_CI_LOW, CLASS_CI_HIGH]) and [N_REACH_AGREE]/145 for reach level (Cohen kappa = [KAPPA_REACH], 95% CI [REACH_CI_LOW, REACH_CI_HIGH]). The [N_DISAGREE] disagreements were listed and adjudicated after both ratings were locked. The revised Supplementary Section S2 and new Table S34 report the full results.

## 四、需要同步更新的位置

- 删除补充材料中只覆盖 14 个试验的旧二次复核段。
- 更新 Supplementary Materials 列表，加入 Table S34。
- 在 Reproducibility Package 中加入：
  - `blind_mapping_PRIVATE.csv`
  - `rater2_completed.csv`
  - `rater1_labels_blinded_PRIVATE.csv`
  - `kappa_summary.csv`
  - `disagreements.csv`
- 回复信 R2.15 不再使用 `Not experimentally addressed`。
