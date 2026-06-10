# 问卷数据模拟器 | Survey Data Simulator

![界面预览](docs/preview.png)

一键生成问卷模拟数据，并自动完成信效度、因子分析、回归与中介等常见统计分析。适合测试问卷设计、熟悉统计流程和教学演示。

> 本工具仅生成**合成数据**，不能冒充真实调研数据。  
> Synthetic data only. Do not present generated data as real research observations.

## 怎么用

双击 `启动问卷模拟器.bat`（或 `start_survey_simulator.bat`），在浏览器中打开页面，左侧调整参数后点击「生成并分析」即可。

可设置样本量、题目数、维度数、Likert 量表、题目同质性、年龄范围、反向题等。研究模型可选：

- **仅量表维度** — 只测试量表结构
- **直接效应模型** — 自变量 → 因变量
- **中介模型** — 自变量 → 中介变量 → 因变量

生成后可下载 CSV 数据、Excel 分析报告和论文用图表。

## 原创与作者

由 **Dr. 豆豆** 原创开发。人工智能博士，擅长时间序列预测，并不定时开源研究与开发工具。

联系邮箱：592236987zed@gmail.com
