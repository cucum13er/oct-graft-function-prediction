# OCT 移植肾功能预测

[English](README.md) · **简体中文**

本仓库提供用于研究光学相干断层扫描（OCT）指标与逝世供者移植肾功能延迟恢复（DGF）关系的代码。可以使用三份已整理的特征表直接运行预测，也可以用单张 OCT B-scan 演示 lumen 分割。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `segmentation/` | 用于 lumen 推理的 Attention Residual U-Net、交互式掩膜审核，以及用于 capsule 的轻量 U-Net 训练和推理 |
| `features/` | 从已接受的掩膜测量形态特征，处理临床和活检数据，并合并空间与临床特征表 |
| `prediction/` | 逐折预处理、相关性筛选和特征选择、六类分类器的网格搜索、带 PCA 的逻辑回归，以及 12 例移植肾的空间特征分析 |
| `figures/` | 预测、形态特征和探索性空间分析的绘图脚本 |
| [`data/`](data/README.md) | 三份预测输入表及下载的模型权重的存放位置 |
| [`examples/lumen_segmentation/`](examples/lumen_segmentation/README.md) | B-scan 示例目录和掩膜审核说明 |

## 配套仓库 OCT Camera Tracking

本仓库负责 lumen 和 capsule 分割与审核、特征合表及移植肾功能预测。[OCT Camera Tracking](https://github.com/cucum13er/oct-camera-tracking) 负责 camera–OCT 同步、手眼标定和三维 B-scan 位姿重建，也提供以 capsule 为参考的对齐和 lumen 空间特征流程。访问该仓库需要 GitHub 权限。

| 数据交接 | 文件和入口 |
| --- | --- |
| 分割 → Tracking | 将已接受的 lumen B-scan 和掩膜分别保存在病例审核目录的 `images/` 和 `masks/` 中。将同批 B-scan 的 capsule 审核结果放入同一目录下的 `capsule_reviewed/`，并保持文件名主体一致。用 `align_capsule_lumen.py --review-root` 指定病例审核目录。[Lumen 工作流与目录布局](https://github.com/cucum13er/oct-camera-tracking/blob/main/LUMEN_WORKFLOW.md) |
| Tracking → 预测 | Tracking 按病例导出前侧和后侧的 occurrence 与 capsule 相对深度特征。预测前按 `case_num` 合并空间特征、所需临床资料、OCT 形态特征和结局，形成 `kidney_spatial_candidates.csv`。[预测输入表结构](data/README.md#prediction-inputs) |

需要相机位姿和 MATLAB 点云时，请参阅 [Camera tracking 与三维重建指南](https://github.com/cucum13er/oct-camera-tracking/blob/main/WORKFLOW.md)。二维 lumen 流程可以直接从已审核掩膜开始。已有分析用特征表时，可以直接开始预测。

## 环境

在仓库根目录创建并激活 Conda 环境。

```sh
conda env create -f environment.yml
conda activate oct-graft-prediction
```

该环境支持特征提取、预测、绘图和分割脚本。Lumen 推理需要预训练的 Attention Residual U-Net 权重。Capsule 训练需要带标注的图像。交互审核需要能打开 OpenCV 窗口的桌面会话。

本研究以 [Prior Labs TabPFN-3 分类器权重](https://huggingface.co/Prior-Labs/tabpfn_3/blob/f82af27a56b1def9fc66403dc2e846bb4e57ff02/tabpfn-v3-classifier-v3_default.ckpt) 为参考。复现归档结果时，请核对运行时选择的权重。脚本使用 TabPFN 包的认证、下载和缓存流程，并从环境或本地 `.env.local` 读取 `TABPFN_TOKEN`。权重适用 [Prior Labs TabPFN-3 许可证](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)。

## 1. 分割 OCT B-scan

从 [Google Drive 权重目录](https://drive.google.com/drive/folders/1U0m6ixyq7SQYFeMDzUmZKMyHjIv-kqf3) 下载研究用的分割模型，将两个文件按原文件名保存到 `data/weights/`。下载较大的 lumen 权重时，Google Drive 可能会要求确认。

| 模型 | 权重文件 | 参数 |
| --- | --- | --- |
| Capsule Small U-Net | [`best_model.keras`](https://drive.google.com/file/d/1wIft0sMBUpv5mYNPa5a0O_PNB5G1i0u2/view) | `--model` |
| Lumen Attention ResUNet | [`resattunet_process_new (copy).hdf5`](https://drive.google.com/file/d/1ZQdvx1J4iV0AAXRECO5TaQS5O1Ay1Z1y/view) | `--weights` |

用以下 SHA-256 校验值检查下载的文件。

```text
5108c5ca238a23e0e32281918fcc2ec49d70faaef135106b432726336b671ba2  best_model.keras
1f6a0ced8f7351e26236e1df665a846a86c99ffcea9dd82e74498e553dc06979  resattunet_process_new (copy).hdf5
```

对[示例目录](examples/lumen_segmentation/README.md)中的三张 OCT B-scan 运行 lumen 模型。审核窗口会显示预测区域。按 **S** 或 **Enter** 可将 B-scan 和二值 lumen 掩膜保存到 `results/lumen_demo/`。

```sh
python segmentation/review_inference.py --input-dir examples/lumen_segmentation --weights "data/weights/resattunet_process_new (copy).hdf5" --output-dir results/lumen_demo
```

`review_inference_top_lumen.py` 在人工审核前按预测的 lumen 面积排序，接受相同的图像、模型权重和输出参数。

要单独演示 capsule 分割，可以对 lumen 审核时保存的 B-scan 运行 capsule 模型。

```sh
python segmentation/infer_capsule_region_segmentation.py --model data/weights/best_model.keras --input-dir results/lumen_demo/images --output-dir results/capsule_demo
```

这两条命令会自动创建输出目录。在每个审核窗口按 **S** 或 **Enter** 保存显示的分割结果。如果在两个窗口分别接受全部三张示例图，便会生成三个 lumen 掩膜和三个 capsule 掩膜。

| 输出目录 | 演示生成的文件 |
| --- | --- |
| `results/lumen_demo/` | `images/` 中的已接受 B-scan、`masks/` 中的二值 lumen PNG、`review_log.csv` |
| `results/capsule_demo/` | `images/` 中的已接受 B-scan、`masks/` 中的二值 capsule PNG、`meta/` 中的逐图 JSON、`review_log.csv` |

## 2. 放置用于分析的特征表

把[三份已合并的 CSV](data/README.md#prediction-inputs) 放到 `data/processed/`。这些表包含预测所用的临床和 OCT 特征，相应分析还包含活检或空间特征。[特征脚本](features/)记录了上游指标的计算方式。示例 B-scan 展示了如何通过分割得到用于形态测量的 lumen 掩膜。

## 3. 运行移植肾预测

`--cohort all` 用于 52 例移植肾，`--cohort biopsy` 用于 33 例移植肾。将每种网格搜索分别写入 `results/models/52` 或 `results/models/33` 下对应的输出目录。

| 分类器 | `prediction/` 中的脚本 | 输出目录名 |
| --- | --- | --- |
| 逻辑回归 | `prediction_kidney_corr_auc_quota_grid_logistic.py` | `logistic_corr_auc_quota_grid` |
| 随机森林 | `prediction_kidney_corr_auc_quota_grid_RF.py` | `random_forest_corr_auc_quota_grid` |
| Extra Trees | `prediction_kidney_corr_auc_quota_grid_extra_trees.py` | `extra_trees_corr_auc_quota_grid` |
| XGBoost | `prediction_kidney_corr_auc_quota_grid_xgboost.py` | `xgboost_corr_auc_quota_grid` |
| CatBoost | `prediction_kidney_corr_auc_quota_grid_catboost.py` | `catboost_corr_auc_quota_grid` |
| TabPFN | `prediction_kidney_corr_auc_quota_grid_tabpfn_more.py` | `tabpfn_corr_auc_quota_grid_more` |

例如，可以运行 52 例移植肾的逻辑回归网格，或运行 33 例活检队列上 PCA 方差保留目标为 85%、90% 和 95% 的逻辑回归网格。

```sh
python prediction/prediction_kidney_corr_auc_quota_grid_logistic.py --cohort all --out-dir results/models/52/logistic_corr_auc_quota_grid
python prediction/prediction_kidney_corr_auc_dim_reduction_quota_grid_hyper_logistic.py --cohort biopsy --out-dir results/models/33/logistic_corr_auc_pca_quota_grid
```

快速试跑时，可用 `--max-param-combinations 1 --max-combinations 1` 并指定独立的输出目录。全量搜索会创建多层子目录。在 Windows 上，如果长路径功能关闭，可以使用较短的仓库路径，或给 `--out-dir` 指定较短的绝对路径。

### 空间特征分析

空间分析的网格包含图 5 代表性逻辑回归配置所用的形态特征配额 1。在该配置中，`C = 0.01`，供者、形态和空间特征的配额分别为 4、1 和 1。

```sh
python prediction/prediction_kidney_oct_spatial_quota_logreg_152to172.py --input-csv data/processed/kidney_spatial_candidates.csv --output-dir results/spatial_12 --exclude-recipient-rrt
python figures/analyze_oct_spatial_donor_quota_grid.py --results-dir results/spatial_12
python figures/make_OCT_spatial_res.py --results-dir results/spatial_12 --features data/processed/kidney_spatial_candidates.csv
```

## 4. 汇总结果

```sh
python prediction/summarize_matched_comparisons.py --results-52 results/models/52 --results-33 results/models/33
```

该命令生成补充材料第 2.2 节中的配对 ROC-AUC 比较。在相同分类器参数和共有特征数量下，分别衡量 52 例队列加入 OCT 形态特征，以及 33 例队列加入活检特征后的变化。

| 输出 | 入口 |
| --- | --- |
| 图 2 和图 4 的预测面板 | `figures/make_prediction_results_figure.py` 和 `figures/make_prediction_results_biopsy_figure.py`，使用网格汇总和保存的 ROC 曲线坐标 |
| 图 3 的形态特征选择与分布 | `figures/make_oct_morphology_feature_figure.py --cohort 52`，使用已有网格汇总和队列特征 CSV |
| 图 5 的探索性空间分析面板 | `figures/make_OCT_spatial_res.py`，使用 12 例移植肾的预测结果和逐折特征选择结果 |
| 完整运行汇总、评估指标和特征选择 | 网格脚本生成的 `quota_grid_summary.csv`、`metrics.csv` 和 `fold_selections.csv` |
| 补充材料的超参数搜索设置和 52 例网格审查 | `prediction/analyze_prediction_results.py` |

分类器输出以 1 表示 DGF、以 0 表示移植肾功能即刻恢复（IGF）。按图注说明，图 5 的 ROC 图以 IGF 为显示的阳性类别。
