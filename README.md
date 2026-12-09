# 知影 · CinePulse（TDC-Rec）—— 电影评分分歧感知与防踩雷推荐系统

> **《大数据架构与技术》课程设计 · 团队开源主仓库**（重庆大学计算机学院）  
> **系统全称**：基于 Spark 与多模数据库协同的电影评分分歧挖掘与个性化推荐系统  
> **公网实机体验**：[http://120.46.180.91:8501](http://120.46.180.91:8501)（华为云 ECS `8 vCPU / 32 GiB` · `systemd` 托管 7×24 在线）

![Hadoop](https://img.shields.io/badge/Hadoop-3.3.6%20(3--Node)-66CCFF?logo=apachehadoop&logoColor=black)
![Spark](https://img.shields.io/badge/Spark-3.5%20SQL%20%7C%20MLlib%20%7C%20Streaming-E25A1C?logo=apachespark&logoColor=white)
![Hive](https://img.shields.io/badge/Hive-3.1.3-FDEE21?logo=apachehive&logoColor=black)
![Weaviate](https://img.shields.io/badge/Weaviate-v1.40.6%20Dual--Vector-00C853)
![MongoDB](https://img.shields.io/badge/MongoDB-7.0-47A248?logo=mongodb&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-In--Process%20OLAP-FFF000?logo=duckdb&logoColor=black)
![ML](https://img.shields.io/badge/Stage2%20Ranker-Hist--GBDT%20(AUC%200.8296)-1D4ED8)
![Streamlit](https://img.shields.io/badge/Web-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)

---

## 目录

- [一、项目背景与核心成果概览](#一项目背景与核心成果概览)
- [二、五层全栈大数据架构与多模协同](#二五层全栈大数据架构与多模协同)
- [三、核心算法：三阶段 TDC-Rec 推荐引擎](#三核心算法三阶段-tdc-rec-推荐引擎)
- [四、量化实验评估与性能基准](#四量化实验评估与性能基准)
- [五、Web 可视化交互产品（三大视图 · 16 张图表）](#五web-可视化交互产品三大视图--16-张图表)
- [六、仓库目录结构与团队分工](#六仓库目录结构与团队分工)
- [七、数据契约、部署运维与复现验证](#七数据契约部署运维与复现验证)
- [八、数据集致谢与声明](#八数据集致谢与声明)

---

## 一、项目背景与核心成果概览

传统电影推荐常以单一平均分和协同过滤为核心，在真实观影决策中容易出现三类痛点：

1. **打破“均分迷信”（分歧感知与防踩雷）**  
   同样 8 分左右的高热影片，《霸王别姬》全员一致力荐（分歧 `20/100`），而《大鱼海棠》（`79/100`）与《无极》（`81/100`）则呈现 1★ 与 5★ 激烈对立。系统通过“香农熵—双峰”耦合分歧指数与用户容忍度，为稳妥防雷派压制争议风险、为猎奇探索派保留风格话题作。
2. **打破“类型偏见”（跨题材去偏与长尾挖掘）**  
   在全库 `140,502` 部豆瓣电影中，动画片（平均贝叶斯口碑 `3.532`）与恐怖片（`2.891`）存在高达 `0.641` 分的天然评分基线差距。系统采用同类型贝叶斯平滑相对分 $Z(i \mid g)$，并融合 `BAAI/bge-small-zh-v1.5` 中文语义向量唤醒 `72,050` 部零交互冷启动长尾影片。
3. **打破“推荐黑盒”（可解释归因、平替闭环与流式预警）**  
   详情抽屉联动呈现 `0–100` 三色分歧标尺、1–5★ 口碑波形、精排核心贡献因子与 MongoDB 正反短评焦点；支持 Weaviate 属性过滤一键跳转 `3` 部同类型零差评平替，并由 Spark Structured Streaming 实现 1★ 差评激增的秒级熔断预警。

| 核心维度 | 定稿实现与实测规模 |
| :--- | :--- |
| **真实全量数据集** | 豆瓣公开数据集 **MovieData-10M**：`140,502` 部电影、`4,169,028` 条有效评分（隔离 `392` 条异常记录）、`600,344` 位用户、`1,048,575` 条短评精选入库 `225,047` 条（覆盖 `17,027` 部电影文档）、`129` 个制片国家/地区 |
| **云端分布式环境** | 华为云华北-北京四 ECS `s7.2xlarge.4`（`8 vCPU / 32 GiB / 196 GiB 数据盘`）：Docker Compose 编排逻辑三节点 `Hadoop 3.3.6 + Hive 3.1.3 + Spark 3.5 + MongoDB 7.0`，宿主机常驻 `Weaviate v1.40.6` 与 `Streamlit + DuckDB`（已配置 `systemd` 开机自启） |
| **三阶段推荐算法** | **TDC-Rec**：`Stage 1` 双向量（ALS 50D + BGE 512D）+ 自适应加权 RRF（`tdc-fusion-v3`）$\rightarrow$ `Stage 2` 时序防穿越 39 维特征机器学习精排（主力 **Hist-GBDT** 240 树，同包支持 **GBDT+LR / FM** 热切）$\rightarrow$ `Stage 3` 非对称 `1.5` 次幂防雷重排 + 单题材 `≤4` 部打散 |
| **关键量化实测** | 全库 18.5 万用户 `Coverage@10` 由 `5.68%` 跃升至 **`33.23%`**（`5.8×`），28,077 名稳妥用户踩雷率 **`0.0000%`**；89.87 万封存测试集 `Hist-GBDT` **`ROC-AUC 0.8296 (+7.06 pp)`**、**`GAUC 0.7857`**；线上 `50` 候选精排 P95 延迟 **`9.93 ms`** |

---

## 二、五层全栈大数据架构与多模协同

```mermaid
flowchart TB
    subgraph L1["L1 分布式存储与集群底座层 (01_cluster_hive)"]
        CLEAN["全量清洗与时间轴 8:2 防穿越切分<br/>clean.py · verify_split.py"]
        HDFS["Hadoop 3.3.6 逻辑三节点 (1 Master + 2 Workers)<br/>HDFS + YARN · Snappy Parquet"]
        HIVE["Apache Hive 3.1.3 离线数仓 (douban_db)<br/>movies (14.05万) · train (327.0万) · test (89.9万)"]
    end

    subgraph L2["L2 分布式批流计算层 (01_cluster_hive · 02_spark_als)"]
        MR["Hadoop MapReduce vs Spark WordCount<br/>125 万条类型—标签基准对比"]
        SPARK_SQL["Spark 3.5 SQL 并行画像<br/>贝叶斯 Z(i|g) · 耦合分歧 C_i · 容忍度 τ_u"]
        ALS["Spark MLlib 分布式建模<br/>ALS 50D 隐向量 · YARN GBT 分布式树"]
        STREAM["Spark Structured Streaming<br/>2min 水位 / 5min 滑窗 1★ 差评激增预警 (9.881s)"]
    end

    subgraph L3["L3 多模在线存储与服务层 (01 · 03_weaviate_stream_eval)"]
        WEAVIATE["Weaviate v1.40.6 (:18080 / gRPC :50052)<br/>50D ALS + 512D BGE 双命名向量 Filtered HNSW"]
        MONGO["MongoDB 7.0 (:27017)<br/>17,027 部 Top-5 好差评 · 摘要缓存 · 流式告警标志"]
        DUCKDB["DuckDB 嵌入式引擎<br/>本地 Parquet 毫秒级 OLAP 与 14 万全库检索"]
    end

    subgraph L4["L4 三阶段 TDC-Rec 推荐与精排层 (02 · 03)"]
        S1["Stage 1：自适应 RRF (tdc-fusion-v3) + Channel B 门控"]
        S2["Stage 2：防穿越 39 维精排 (0.46MB ml_ranker_bundle.joblib)<br/>Hist-GBDT (240树) · GBDT+LR · FM (k=16) · L2-LR"]
        S3["Stage 3：非对称 1.5 次幂防雷重排 + 零差评平替 (C < 0.50)"]
    end

    subgraph L5["L5 公网 Web 交互与评测看板 (04_web_app · :8501)"]
        V1["发现电影：Streaming 预警 · 多引擎推荐 · AI 排雷 · 搜片/情境找片"]
        V2["口碑全景：129 国平面/3D 地球仪 · 题材波形 · 四象限 · 热力矩阵"]
        V3["观影发现：长尾分布 · Full-Ranking 消融 · 6 模型对比 · YARN/在线延迟"]
    end

    CLEAN --> HDFS --> HIVE
    CLEAN --> MONGO
    HDFS --> MR
    HIVE --> SPARK_SQL --> ALS
    STREAM --> MONGO
    ALS --> WEAVIATE
    SPARK_SQL --> DUCKDB
    WEAVIATE --> S1 --> S2 --> S3
    MONGO --> S3
    S3 --> V1
    DUCKDB --> V1
    DUCKDB --> V2
    SPARK_SQL --> V3
    MR -.-> V3
```

| 平台组件 | 运行形态与端口 | 在本系统中的核心业务职责 |
| :--- | :--- | :--- |
| **Hadoop 3.3.6 (HDFS + YARN)** | Docker 逻辑 3 节点 (`master` + `worker1` + `worker2`) | 存储 416.9 万条 Snappy Parquet 评分及宽表；YARN 调度 Spark 作业与 MapReduce WordCount |
| **Apache Hive 3.1.3** | Docker 容器 (`metastore :9083` + `hive :10000`) | 托管 `douban_db` 三张外部表，实现计算与元数据解耦 |
| **Apache Spark 3.5** | YARN Client/Cluster + Structured Streaming | Spark SQL 并行画像、MLlib ALS 50D 与 YARN GBT 分布式建树、5 分钟滑动窗口差评预警 |
| **Weaviate v1.40.6** | 宿主机 `systemd` 常驻 (`:18080` / gRPC `:50052`) | 单集合管理 `140,502 × (50D ALS + 512D BGE)` 双命名向量，承担双通道召回、情境搜片与零差评平替 |
| **MongoDB 7.0** | Docker 容器 (`:27017`) | 存储 `douban_db.movie_reviews` 变长好差评文档、排雷看点缓存及流式 `stream_alert` 标志位 |
| **DuckDB（嵌入式）** | 进程内只读分析 | 毫秒级查询 `movie_features.parquet` 与 `user_profiles.parquet`，支撑 14 万全库检索与 16 张图表渲染 |

---

## 三、核心算法：三阶段 TDC-Rec 推荐引擎

### 3.1 离线特征底座与耦合分歧建模（Spark SQL + ALS）

仅基于 `train_ratings`（`3,270,299` 条，按用户时间轴前 `80%` 严格隔离，确保 $\max(t_{\text{train}}) \le \min(t_{\text{test}})$）完成建模：

1. **同类型贝叶斯平滑相对分 $Z(i \mid g)$**：以主类型 $g$ 的全局均分 $\mu_g$、标准差 $\sigma_g$ 和先验平滑权重 $m = 20$ 消除跨题材天然基线差异与极小样本噪声：
   $$R_{\text{Bayes}}(i) = \frac{n_i \cdot \bar{r}_i + 20 \cdot \mu_g}{n_i + 20}, \qquad Z(i \mid g) = \frac{R_{\text{Bayes}}(i) - \mu_g}{\sigma_g}$$
2. **“香农熵—双峰”耦合分歧指数 $C_i \in [0, 1]$**：融合归一化标准差 $\tilde{\sigma}_i = \sigma_i / 2.0$、好差评双峰极化度 $B_i = 4 \cdot P(r \ge 4) \cdot P(r \le 2)$ 与五档归一化香农熵 $\tilde{H}_i$：
   $$C_i = \frac{n_i}{n_i + 20} \times \left( 0.40 \cdot \tilde{\sigma}_i + 0.35 \cdot B_i + 0.25 \cdot \tilde{H}_i \right)$$
   前端与分析将原始 $C_i$ 分段线性校准至 **`0–100` 三色直观标尺**：`[0, 0.28]` $\rightarrow$ **`0–35`（口碑一致 · 翡翠绿）**；`(0.28, 0.50)` $\rightarrow$ **`36–69`（温和分化 · 琥珀黄）**；`[0.50, 1.00]` $\rightarrow$ **`70–100`（两极争议 · 警示红）**。
3. **600,344 位用户容忍度 $\tau_u$ 三分群画像**：`稳妥防雷派`（$\tau_u < 0.28$，`89,651` 人，占比 `14.93%`）、`均衡观影派`（$0.28 \le \tau_u \le 0.50$，`483,384` 人，占比 `80.52%`）、`猎奇探索派`（$\tau_u > 0.50$，`27,309` 人，占比 `4.55%`）。
4. **Spark MLlib ALS 协同隐因子**：`rank=50, maxIter=10, regParam=0.1`，产出 `600,344` 条用户 50D 向量与 `67,329` 条电影 50D 向量。

### 3.2 在线三阶段推理链路与两阶段防穿越精排

- **Stage 1 · 双向量检索 + 自适应加权 RRF（`tdc-fusion-v3`）**：  
  在 Weaviate 中并行检索 `collaborative (50D)` 与 `semantic (512D BGE)`，按用户历史评分数动态调整融合权重与平滑常数 $k$（`0` 条：`50% / 50%, k=60`；`1–9` 条：`70% / 30%, k=100`；`≥10` 条：`60% / 40%, k=60`）：
  $$S_{\text{RRF}}(u, i) = (k + 1) \left[ \frac{w_{\text{ALS}}}{k + r_{\text{ALS}}} + \frac{1 - w_{\text{ALS}}}{k + r_{\text{BGE}}} \right]$$
  在线服务层叠加 **Channel B 门控机制**，在“主流口碑 / 经典热片”模式下按用户风险区间补充高样本代表作，同时保留“全库挖宝”无门槛长尾探索通道。
- **Stage 2 · 两阶段防穿越切分与轻量级机器学习精排**：  
  为彻底消除复用训练集导致的 Stacking 过拟合（实测直接复用时 ALS 训练集内 AUC 虚高达 `0.9748`），`02_spark_als/prepare_ml_dataset.py` 将训练评分沿用户时间轴二次切分为 **Stage-1（前 75% · `2,490,122` 条）** 与 **Stage-2（后 25% · `780,177` 条）**，与 **`898,729` 条封存测试集**完全隔离（切分后 Stage-2 上 ALS 内积 AUC 回归 `0.7662`，与测试集 `0.7601` 高度一致）。  
  在无穿越样本上构建 **21 维稠密特征**（协同匹配 4 维 + 影片口碑分歧 6 维 + 用户严苛画像 5 维 + 交叉风险 6 维）与 **18 维稀疏 One-Hot 特征**（`15` 高频主类型 + `3` 类用户风险画像），横向对比 `L2-LR`、`Spark YARN GBT`、`FM (k=16)`、`GBDT+LR` 与 **`Hist-GBDT`（240 棵树，连续特征直方图分箱分裂 + 残差迭代拟合 LogLoss 负梯度）**，以 **Hist-GBDT** 作为精度与校准双冠主力，并将 `Hist-GBDT / GBDT+LR / FM` 共同封装为仅 **`0.46 MB`** 的 `ml_ranker_bundle.joblib` 支持前端热切换。
- **Stage 3 · 非对称 `1.5` 次幂防雷重排 + 平替与实时预警**：  
  在线依据 `Stage 2` 预测合拍度概率 $P_{\text{ML}}(u, i)$ 进行非对称风险校准（`03_weaviate_stream_eval/ml_ranker.py`）：
  $$\text{RankScore}(u, i) = P_{\text{ML}}(u, i) - 0.65 \cdot \mathbb{I}(\tau_u \le 0.5) \cdot \max(0, C_i - \tau_u)^{1.5} + 0.26 \cdot \mathbb{I}(\tau_u > 0.5) \cdot C_i$$
  截取 `Top-10` 时强制单一主类型至多入选 `4` 部；详情页支持从 MongoDB 读取精选正反短评看点并在 Weaviate 检索 $C < 0.50$ 的同主类型 `3` 部平替；`01_cluster_hive/stream_alert.py` 基于 2 分钟 Watermark、5 分钟滑动窗口（1 分钟步长）监控 1★ 差评激增（阈值 `≥5` 条）并原子写入 MongoDB 告警。

---

## 四、量化实验评估与性能基准

> 所有数据均可直接在仓库 [`analysis/`](analysis/) 目录对应的真实 CSV/JSON 中逐行核验。

### 4.1 全库 185,149 用户 Top-10 离线消融（Full-Ranking 14 万全库选 10）

| 评测模型 | NDCG@10 ↑ | Recall@10 ↑ | 全库覆盖 Coverage@10 ↑ | 稳妥用户踩雷 Landmine@10 ↓ | 类型偏差 GenreErr@10 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1 热门高分基线 | `0.000342` | `0.0774%` | `0.0085%` | `0.0000%` | `0.9173` |
| B2 标准 Spark ALS | `0.001887` | `0.2900%` | `5.6754%` | `0.0200%` | `0.7325` |
| B3 纯语义向量检索 | `0.000061` | `0.0105%` | `5.7408%` | `0.0833%` | `0.2749` |
| **Ours（TDC-Rec）** | **`0.002861 (+51.7%)`** | **`0.4259% (+46.9%)`** | **`33.2251% (5.8× ALS)`** | **`0.0000%（28,077人零踩雷）`** | **`0.4811 (-34.3%)`** |

### 4.2 自适应加权 RRF（`tdc-fusion-v3`）50,000 独立用户验证

- 整体相对旧版基准：**NDCG@10 提升 `+37.8%`**（`0.003108` $\rightarrow$ `0.004284`，Bootstrap 95% CI `[+0.00097, +0.00138]`），**Recall@10 提升 `+23.9%`**（`0.484%` $\rightarrow$ `0.599%`，95% CI `[+0.086%, +0.146%]`），独立去重覆盖影片突破 `40,005` 部，7,538 名稳妥防雷派用户持续保持 **`0.0000%` 踩雷**；
- 分层增益：1–9 条低频用户 NDCG@10 **`+38.9%`**，10–29 条中频用户 **`+51.1%`**，30+ 条高频用户 **`+1.5%`**。

### 4.3 898,729 条封存未见评分 6 组精排模型实测（64,828 用户 GAUC）

| 精排模型 | 运行引擎 / 架构 | ROC-AUC ↑ | 用户内 GAUC ↑ | PR-AUC ↑ | LogLoss ↓ | Accuracy ↑ | 训练耗时 / YARN ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ALS_Dot（基线） | Spark MLlib ALS | `0.7590` | `0.7713` | `0.7376` | `0.5942` | `70.75%` | `0.24 s` |
| L2-LR（21 维稠密） | scikit-learn LR | `0.8186 (+5.96 pp)` | `0.7815` | `0.7798` | `0.5187` | `73.87%` | `1.78 s` |
| Spark YARN GBT | Spark YARN 2-Worker | `0.8249 (+6.60 pp)` | `0.7817` | `0.7874` | `0.5109` | `74.35%` | `43.49 s` (`...0004`) |
| FM 分解机 (`k=16`) | NumPy AdaGrad (39 维) | `0.8272 (+6.83 pp)` | `0.7855` | `0.7892` | `0.5062` | `74.68%` | `3.41 s` |
| GBDT+LR 树叶交叉 | Trees + Sparse LR | `0.8280 (+6.91 pp)` | `0.7841` | `0.7909` | `0.5056` | `74.71%` | `34.04 s` |
| **★ Hist-GBDT（240 树）** | **scikit-learn HistGBDT** | **`0.8296 (+7.06 pp)`** | **`0.7857`** | **`0.7928`** | **`0.5034`** | **`74.83%`** | **`6.58 s`** |

- **置换特征重要性 TOP 5（$\Delta\text{AUC}$）**：ALS 协同内积（`+0.0749`）、电影贝叶斯口碑（`+0.0501`）、用户观影总数 log（`+0.0329`）、用户协同活跃模长（`+0.0114`）、用户历史好评率（`+0.0101`）；ROC 局部放大窗中 $\Delta\text{TPR}$ 最高增益达 **`+10.1%`**。

### 4.4 大数据并行测速与在线毫秒级延迟基准

- **WordCount 基准（`1,250,471` 条类型—标签记录）**：Hadoop Streaming MapReduce 三轮中位数 **`17.609 s`** vs Spark YARN PySpark 中位数 **`23.759 s`**，输出 **SHA-256 100% 一致**；
- **Spark YARN 特征工程并行加速比**：1 Worker `54.940 s` $\rightarrow$ 2 Workers **`45.745 s`**（**`1.201×`**）；
- **在线端到端延迟**：Weaviate 双向量个性化推荐 `P50 38.50 ms / P95 44.70 ms`；BGE 一句话语义搜片 `P50 0.02 ms / P95 17.34 ms`；MongoDB + Weaviate 排雷与平替 `P50 45.52 ms / P95 68.41 ms`；ML 精排推理（50 候选） **`P95 9.93 ms`**；Spark Streaming 差评预警 **`9.881 s`**。

---

## 五、Web 可视化交互产品（三大视图 · 16 张图表）

前端应用（[`04_web_app/`](04_web_app/)）基于 **Streamlit + DuckDB + Plotly** 构建，运行于华为云公网 [http://120.46.180.91:8501](http://120.46.180.91:8501)：

1. **发现电影（Recommend & Search）**  
   - **Spark Streaming 实时熔断跑马灯**：置顶捕获近期 1★ 差评激增影片（《无极》《捉妖记》《魔宫魅影》），点击直达排雷抽屉；  
   - **华语高热代表作 & 个性化多阶段推荐**：支持三类画像（稳妥防雷 / 均衡观影 / 猎奇探索）、三档选片（经典热片 / 主流口碑 / 全库挖宝）、地区题材筛选，以及 **Hist-GBDT / GBDT+LR / FM / 规则对照** 4 套引擎一键热切；  
   - **AI 口碑排雷与平替抽屉**：直观呈现 `0–100` 三色分歧标尺与个人警戒线、1–5★ 星级波形、合拍度因子归因、MongoDB 五星/一星短评看点对照与 Weaviate `3` 部同类型零差评平替；  
   - **双模搜片**：14 万全库 DuckDB 多维即时检索 + BGE 三路径意图感知中文情境找片（`scene_search.py`，支持“过滤高争议”开关）。
2. **口碑全景（Panorama）**  
   - 覆盖 `129` 个国家/地区 ISO-3 的「分歧指数 / 平均口碑 / 影片产量」**世界平面 & 3D 地球仪**联动分析 + 主要产区 TOP 8（已基于有效样本 `≥20` 部、共 `31,332` 部与校准后的 `0–100` 标尺对齐）；  
   - 联动呈现**各题材 1–5 星评分结构图**、**题材口碑 × 分歧四象限气泡图**与**产区 × 题材分歧矩阵热力图**。
3. **观影发现（Discovery & Benchmark）**  
   - 透明呈现全库星级分布、60 万用户画像占比、电影获评次数长尾幂律曲线、Full-Ranking 四模型对比、代表性用户 TDC-Rec 非对称重排位次迁移、`6` 模型对照及 ROC 局部放大、GBDT 置换特征 TOP 10、YARN 并行实测与在线 P50/P95 延迟遥测。

---

## 六、仓库目录结构与团队分工

| 成员 | 分支与专属目录 | 核心职责与代码交付 |
| :--- | :--- | :--- |
| **丁厚凯（组长 / 1 号）** | `dev-1` · [`01_cluster_hive/`](01_cluster_hive/)、[`analysis/01_data/`](analysis/01_data/) | ECS 环境与 Docker Compose 7 容器逻辑 3 节点集群编排、`systemd` 自启配置；全量清洗与时间轴 8:2 切分；Hive 外部表与 MongoDB 短评入库；MapReduce vs Spark WordCount 测速；Spark Structured Streaming 实时预警 |
| **梁晋豪（2 号）** | `dev-2` · [`02_spark_als/`](02_spark_als/)、[`analysis/02_spark/`](analysis/02_spark/) | Spark SQL 电影与 60 万用户画像；Spark MLlib ALS (50D) 与 YARN GBT 分布式训练；两阶段防穿越精排数据集构造、6 模型对比及特征置换消融；全库 Top-10 离线评测与单/双 Worker 测速 |
| **董庄泽（3 号）** | `dev-3` · [`03_weaviate_stream_eval/`](03_weaviate_stream_eval/)、[`analysis/03_eval/`](analysis/03_eval/) | BAAI/bge-small-zh-v1.5 512D 语义向量编码与 Weaviate 双命名向量建库；自适应加权 RRF（`tdc-fusion-v3`）5 万用户分层验证；`ml_ranker.py` 在线多引擎推理、`rec_service.py` 接口、延迟压测与单元测试 |
| **刘泽慧（4 号）** | `dev-4` · [`04_web_app/`](04_web_app/)、[`docs/`](docs/) | Streamlit + DuckDB + Plotly 三视图公网 Web 系统；16 张交互图表与三路径情境找片集成；Playwright 全链路/实机回归测试（`verify.py`、`verify_live.py`）；课程报告与答辩 PPT 统合 |

```text
douban-rec-system/
├── docker-compose.yml              # 华为云 ECS 7 容器分布式集群与多模数据库编排
├── 01_cluster_hive/                # [1号] 清洗切分 clean.py、Hive/Mongo 入库、WordCount、stream_alert.py、install_autostart.sh
├── 02_spark_als/                   # [2号] Spark 特征/ALS、防穿越数据集 prepare_ml_dataset.py、train_ml_rankers.py、eval_offline.py
├── 03_weaviate_stream_eval/        # [3号] 语义编码、Weaviate 建库、fusion_policy.py、ml_ranker.py、rec_service.py、tests/
├── 04_web_app/                     # [4号] app.py、charts.py、scene_search.py、service_access.py、verify_live.py、export_charts.py
├── analysis/                       # 契约化实测统计 CSV 与评测摘要 (01_data / 02_spark / 03_eval/tdc_fusion_v3)
├── docs/                           # 阶段性课程报告归档 (course_report/) 与答辩 PPT/讲稿 (defense_ppt/)
├── screenshots/                    # HDFS / YARN 节点、全量验收及 WordCount 存证截图
└── README.md
```

---

## 七、数据契约、部署运维与复现验证

### 7.1 四模块核心数据与服务契约

1. **`movie_features.parquet`**（`02` $\rightarrow$ `03` / `04`）：含 `movie_id, title, cover_url, year, genres, main_genre, regions, tags, storyline, rating_count, bayesian_rating, z_genre_score, controversy_score, archetype_label, hist_5bins`（15 项）。
2. **`user_profiles.parquet`**（`02` $\rightarrow$ `03` / `04`）：含 `user_id, rating_count, tolerance_tau, user_type_label, genre_pref_json`（5 项）。
3. **统计宽表**（`analysis/02_spark/`）：`genre_stats.csv`、`region_stats.csv`、`genre_region_stats.csv`、`ml_ranker_metrics.csv`、`ml_feature_importance.csv` 等。
4. **MongoDB `douban_db.movie_reviews`**：含 `movie_id, pos_comments, neg_comments, ai_summary, stream_alert, recent_drop_msg`，由 [`01_cluster_hive/mongo_store.py`](01_cluster_hive/mongo_store.py) 统一读写。
5. **在线推荐服务接口**（[`03_weaviate_stream_eval/rec_service.py`](03_weaviate_stream_eval/rec_service.py)）：
   - `get_user_recommendations(user_id, genre_filter=None, top_k=10, min_ratings=0)`
   - `search_by_scene(query_text, avoid_controversy=True, top_k=10)`
   - `get_controversy_detail_and_twins(movie_id)`

### 7.2 典型运行、自启与验收命令

```bash
# 1. 部署分布式集群、Hive 发布、WordCount 基准与 MongoDB/Streaming 验收（ECS 数据盘挂在 /srv/douban-data）
bash 01_cluster_hive/deploy.sh
bash 01_cluster_hive/validate_services.sh
bash /srv/douban-data/outputs/full-v1/check_handoff.sh

# 2. Spark 离线特征、ALS 与两阶段防穿越 ML 精排训练
spark-submit --master yarn 02_spark_als/feature_engineering.py --input-parquet /srv/douban-data/outputs/full-v1/parquet --output /srv/douban-data/outputs/member2/full-v1
spark-submit --master yarn 02_spark_als/als_train.py --input-parquet /srv/douban-data/outputs/full-v1/parquet --output /srv/douban-data/outputs/member2/full-v1
python 02_spark_als/prepare_ml_dataset.py split && python 02_spark_als/prepare_ml_dataset.py build
python 02_spark_als/train_ml_rankers.py

# 3. 推荐核心单测 & 在线延迟压测
cd 03_weaviate_stream_eval && python -m pytest -q
python benchmark_service.py /srv/douban-data/outputs/member2/full-v1/artifacts/als_factors.parquet /srv/douban-data/outputs/member2/full-v1/artifacts/user_profiles.parquet /srv/douban-data/outputs/member2/full-v1/artifacts/eval_users

# 4. 配置 Weaviate + Streamlit 公网 Web 开机自启 & 全栈实机回归验收
sudo bash 01_cluster_hive/install_autostart.sh
cd 04_web_app && bash run.sh
.venv/bin/python verify_live.py
```

---

## 八、数据集致谢与声明

本项目使用公开学术数据集 **MovieData-10M**（豆瓣电影与影评数据集，由中南大学刘帝伟等研究者整理发布），仅用于《大数据架构与技术》课程教学研究与实验验证。原始数据（`>50 MB`）、Parquet 宽表与持久化卷不纳入 Git 仓库追踪。
