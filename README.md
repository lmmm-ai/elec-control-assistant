# 电赛控制类赛题分析与控制方案选型助手

面向全国大学生电子设计竞赛控制类赛题的课程设计项目。输入赛题后，系统会：

- 拆解控制目标、控制量、测量量、硬指标、测试条件和待确认信息；
- 从知识库检索往届控制类赛题、控制方案卡片和测试指标卡片；
- 给出 2~3 个控制方案候选和对比；
- 生成测试计划、风险清单和自查表；
- 支持方案对比、训练模式、对已有分析继续追问；
- 支持“方案评审”：输入当前赛题与队伍方案草稿，对照硬指标和知识库找缺口、测试缺口与修改优先级；
- 分析结果可生成“需求—方案—指标—测试”追溯矩阵、一页决策摘要和可编辑测试计划（CSV 导出）；
- “外赛体验”页签额外提供蓝桥杯嵌入式、嵌入式芯片与系统设计竞赛 NXP 选题的体验分析。

主项目范围仍是**电赛控制类**；“外赛体验”是单独的实验模式，不接入控制类知识库。

## 本地运行

```powershell
python -m pip install -r requirements.txt
copy .env.example .env
# 在 .env 中填写 LLM_API_KEY 等配置
streamlit run streamlit_app.py --server.port 8501
```

## Streamlit Community Cloud

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=lmmm-ai/elec-control-assistant&branch=main&mainModule=streamlit_app.py)

1. 将本仓库推送到 GitHub；
2. 登录 <https://share.streamlit.io>，选择本仓库；
3. Main file path 填 `streamlit_app.py`；
4. 在 App settings → Secrets 中填入：

```toml
LLM_API_KEY = "your-qianfan-api-key"
LLM_BASE_URL = "https://qianfan.baidubce.com/v2"
LLM_MODEL = "deepseek-v4.1-flash-1214"
VISION_MODEL = "qwen3.5-35b-a3b"
EMBEDDING_MODEL = "bge-large-zh"
```

不要把真实密钥写进仓库，也不要提交 `.env` 或 `.streamlit/secrets.toml`。

## 说明

- 课设主测试集和实验报告材料保留在原始开发目录的 `experiments/` 中，本仓库只放部署所需的代码、知识库和外赛体验题；
- Streamlit Cloud 的文件系统是临时的，SQLite 分析记录可能在重新部署后重置；
- 知识库来源与使用边界见 `knowledge_base/README.md`。
