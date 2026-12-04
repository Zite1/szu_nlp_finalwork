# QEvasion 跨场景迁移与数据效率研究

本目录是自然语言处理期末大作业的独立项目。研究主线为：复现 QEvasion 回答清晰度分类，迁移到 QNLI，并比较使用 10%、30%、100% 目标域标注数据时的性能与成本。

## 目录

- `src/run_data_efficiency.py`：TF-IDF 基线、直接迁移、QNLI 适配和数据效率扩展。
- `src/train_roberta.py`：RoBERTa-base 回答清晰度句对微调。
- `outputs/`：指标、逐样本预测和图表。

## 运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\download_data.py
.\.venv\Scripts\python.exe .\src\run_data_efficiency.py
.\.venv\Scripts\python.exe .\src\train_roberta.py
```

若已离线保存 RoBERTa-base，可指定：

```powershell
$env:ROBERTA_BASE_PATH='路径\roberta-base'
.\.venv\Scripts\python.exe .\src\train_roberta.py
```

固定随机种子为 13、42、77（RoBERTa 为 42）。完整数据文件未上传，可根据仓库根目录的 `DATA_CHECKSUMS.sha256` 从官方数据源重新下载并核验。
模型也未上传，过大的文件上传不了。

若 Hugging Face 官方地址不可访问，可运行 `download_data.py --endpoint https://hf-mirror.com`。
