# LRSA：原生分块三维几何异常定位实验

本目录整理了当前论文对应的已完成实验：原生分块能否改善定位，以及LRSA相对全局SDPA、Swin-T的精度、时间与存储取舍。正文数值和结果文件保留原精度，没有重新运行实验或替换数据。

## 阅读与运行入口

- [实验整理报告](docs/EXPERIMENTS_ZH.md)：研究问题、比较矩阵、关键结果、计时范围及实际适用条件。
- [复现步骤](docs/REPRODUCING.md)：安装、数据目录、权重、单配置命令、四视图、外部基线和匹配计时。
- [结果文件说明](results/README.md)：论文表格、逐类别/种子结果、单位和统计口径。
- [来源与署名](THIRD_PARTY_NOTICES.md)：LRSA、骨干、数据集与官方对照的来源。
- [上传方法](docs/GITHUB_UPLOAD.md)：将本目录作为独立仓库上传GitHub。

无需安装深度学习依赖即可查看和核对结果：

```bash
python summarize.py
python verify_release.py
```

## 已完成实验

| 组别 | 配置 | 数据与随机性 | 结果文件 |
| --- | --- | --- | --- |
| 六配置主对照 | LRSA、同权重全局SDPA、Swin-T × G640/L640 | 十类别、三个建库种子；180单元 | results/accuracy.csv、detail/accuracy_by_unit.csv |
| 匹配在线计时 | 六配置 × 十类别 × 六独立进程块 | seed42；360记录 | results/efficiency.csv、detail/timing_by_block.csv |
| LRSA四视图 | G640、L640、GL640、G1280 | 十类别、三个建库种子 | results/lrsa_view_comparison.csv、detail/lrsa_four_view_by_unit.csv |
| 外部完整方法 | FPFH、Depth-iNet | 十类别、三个建库种子 | results/external_baselines.csv、detail/external_baselines_by_unit.csv |
| 定位诊断 | 缺陷尺度、边界/内部/重叠区、固定案例 | 保留原GT与真实失败样本索引 | results/boundary_macro.csv、gt_components.csv、detail/fixed_cases.json |

网络保持冻结，三个种子只改变正常库抽样。主对照每类保存20,000个描述子；LRSA与全局SDPA为384维，Swin-T为672维，因此字节预算不同。四视图GL640的整图、局部分支各10,000个描述子。

## 主要判断

1. LRSA的AP从23.29%升到25.58%，增加2.29个百分点，Bonferroni单项98.333%区间为[1.55, 3.03]。七类提高，foam、rope和tire下降；小缺陷召回增量的95%区间跨零。
2. 分块增加整图处理时间。匹配P50由59.53 ms增至96.55 ms。相同L640下，LRSA比同权重全局SDPA少用约45%的配对P50时间，AP低4.85个百分点。
3. Swin-T在L640下AP为34.58%、P50为88.01 ms，定位和耗时均优于LRSA。LRSA的正常库和峰值已分配显存分别少42.86%和22.18%，图像AUROC较高。
4. GL640比L640只增加0.30个百分点AP；G1280的AP为13.87%。FPFH定位AP为41.05%，高于LRSA；Depth-iNet为8.75%。

## 发布包与原工程的关系

核心分块、正常候选归并、重建、校准、HGC、模型和精确评价实现按原文件复制，SHA-256来源见provenance。便携入口去除了原工程对本机路径、队列和收据的依赖；原始结果独立保存在results中。便携入口已经完成的检查见provenance/release_validation.json，本次整理未进行完整GPU重跑。

论文的流程图保持原图，放在assets中；实验表格以原CSV提供。原始扫描、图像、预训练权重和大型中间产物按复现说明另行获取，未包含在本仓库。完整论文草稿和文献PDF库未加入发布包。
