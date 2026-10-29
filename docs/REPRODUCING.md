# 复现步骤

## 环境

原始主实验：Windows、Python 3.9.19、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、RTX 5070 Ti 16GB。优先采用原始Python版本复现；保留的NumPy/SciPy等版本见requirements.txt。首先用CUDA对应的PyTorch安装源安装，再装其余依赖。本次发布的CPU检查使用原项目解释器，详见验证记录；没有在其他操作系统完成GPU复现。

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-cuda.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

若只读结果，无需安装torch：`python summarize.py`及`python verify_release.py`使用标准库。

## 数据集与权重

从[MVTec官方页面](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad)下载MVTec 3D-AD，保留官方结构，不把数据提交到GitHub：

```text
mvtec_3d_ad/
  bagel/
    train/good/xyz/000.tiff
    validation/good/xyz/000.tiff
    test/good/xyz/000.tiff
    test/bent/xyz/000.tiff
    test/bent/gt/000.png
  cable_gland/
  ...
```

以上异常名称用于示意，以configs/dataset_manifest.json中的实际路径为准。入口核对清单中的XYZ/GT SHA-256及顺序；版本不一致时报告具体文件，不自动改清单。

按configs/experiment.json中的download链接手动下载：

- `weights/lrformer_tiny.pth`：SHA-256 `8649f8c69c44cf0df92fef8fd1987fdf86c0e3972bac62eb03bcb50ea547a395`。
- `weights/swin_t-704ceda3.pth`：SHA-256 `704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b`。

入口严格加载对应权重，不自动下载。LRSA与全局SDPA使用同一LRFormer权重。权重获取页面及归属见THIRD_PARTY_NOTICES.md。

## 六配置与四视图

以下命令实际运行一个单元，输出为`outputs/<category>/<system>/<view>/<seed>/`，已有单元不会覆盖：

```bash
python run.py --data-root /path/to/mvtec_3d_ad --category bagel --system lrsa_q16 --view L640 --seed 42
python run.py --data-root /path/to/mvtec_3d_ad --category bagel --system global_sdpa --view L640 --seed 42
python run.py --data-root /path/to/mvtec_3d_ad --category bagel --system swin_t --view G640 --seed 7
python run.py --data-root /path/to/mvtec_3d_ad --category bagel --system lrsa_q16 --view GL640 --seed 123
python run.py --data-root /path/to/mvtec_3d_ad --category bagel --system lrsa_q16 --view G1280 --seed 42
```

主矩阵为十类别×三骨干×两视图×三种子；四视图只为LRSA登记。参数与类别见configs/experiment.json。每个入口先用train/good拟合HGC和建库，再用validation/good确定尺度与阈值，然后生成测试图并按原始GT评价。`maps/`保存测试分数及索引，`metrics.json`保存指标和逐图结果，`indices_*.npy`保存正常抽样位置。图像分数为有效区域最大分数。

精确原生像素AP/AUPRO需要按类别合并并排序像素，内存量级随扫描尺寸和数量变化。评价入口沿用约160字节/测试像素加2GiB的工作内存检查；不足时保留已输出的异常图，释放内存后可调用`experiment.runtime.evaluate`重算指标。磁盘空间需容纳正常库和原生测试异常图，不提供大型缓存打包。

`--device cpu`用于调试和数值检查，CPU运行时间不与GPU表比较。global_sdpa在CUDA上强制efficient融合后端并核验实际内核，CPU使用PyTorch自动后端。q16、HGC、步长640和总20k预算保持固定。

## 六配置匹配计时

先完成该类别六配置的seed42单元，再分别启动六个独立进程（`--block 0`到`--block 5`）：

```bash
python timing.py --data-root /path/to/mvtec_3d_ad --category bagel --block 0
```

每个进程按循环换序测量全部六配置，10次验证预热，覆盖该类全部测试XYZ；结果在`outputs/timing/<category>/<block>/timing.json`。原始论文结果仍是results中的记录；四视图使用独立计时协议，其原值及源代码已提供。相同硬件、软件及空闲状态是比较绝对毫秒值的条件。

## FPFH与Depth-iNet完整方法对照

在独立环境中安装requirements-baselines.txt和同版本PyTorch，再获取官方3D-ADS源代码：

```bash
git clone https://github.com/eliahuhorwitz/3D-ADS.git third_party/3D-ADS
git -C third_party/3D-ADS checkout 612eb7b3ef873212461a836861c480eece7fd6e3
python -m pip install -r requirements-baselines.txt
python baseline.py --data-root /path/to/mvtec_3d_ad --category bagel --method FPFH --seed 42
python baseline.py --data-root /path/to/mvtec_3d_ad --category bagel --method Depth_iNet --seed 42
```

官方构造器可能下载其预训练权重并自动选择CUDA，按上游说明准备缓存。入口要求干净的固定提交，保留224输入、官方10% coreset及原图上采样/无效位置置零。原始GT只用于评价；上游predict接口所需的零掩码占位符不会进入指标计算。构造器重置种子后再次设置指定种子，与原实验一致。

## 原始统计与便携入口的分工

`run.py`输出单配置点估计；`timing.py`测量六配置；`summarize.py`核验已发布的180单元汇总。35项配对区间直接保留原CSV，原始bootstrap、统计、空间诊断、外部对照代码在reference_execution中。原始代码依赖冻结队列的协议和收据，作为可核查来源保存，不将其声明为一键启动工具。便携入口没有重新执行完整bootstrap或完整GPU矩阵，本次检查范围在provenance/release_validation.json中明确记录。
