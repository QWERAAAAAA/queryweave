<div align="center">

# QueryWeave：电商售后客服 Agent 系统

**Agentic Workflow | Context Engineering | RAG | Agent 评测** 

**一个把模型自由度关进可审计、可恢复、可回归边界里的售后智能体系统。**

[快速开始](#quick-start) • [功能演示](#features) • [项目亮点](#highlights) • [系统架构](#architecture) • [技术栈](#tech-stack) • [Agent 评测](#evaluation) • [项目结构](#structure) • [能力边界](#limitations)

</div>

---

## 📖 项目介绍

电商售后是典型的**资金敏感场景**：一次重复打款、一次越权查到别人的订单、一次没有单据却说“已为您退款”，代价远大于回答不够流畅。单纯把用户问题丢给大模型，很容易出现幻觉承诺、重复执行、跨轮失忆和越权访问。

`QueryWeave` 要解决的就是这个问题：

- 用户用自然语言描述售后诉求，系统自动识别意图并锚定订单；
- Agent 通过 Function Calling 查订单、查物流、检索政策、发起流程；
- **模型只负责决策，资金类写操作由确定性流程引擎执行**，全过程可审计；
- 政策问答用 RAG 提供证据，回答必须引用 doc_id；
- 通过 Golden Set、LLM-as-a-Judge、检索评测与 Bad Case 回流持续迭代。

项目基于 [HKUDS/nanobot](https://github.com/HKUDS/nanobot) 开源 Agent 框架学习并二次开发：学习并复用了其 AgentLoop 的工具调用思想、Tool schema 抽象与多 Provider LLM 接入，业务层（编排、工具、流程引擎、状态机、评测）为本仓库独立实现。

---

<a id="features"></a>

## 🎬 功能演示

### 1. 登录与身份绑定

手机号 + 验证码登录，令牌绑定 `customer_id`；服务端忽略请求体里的客户身份，防止越权查单。演示模式下可从 225 个合成客户中任选其一。

![登录页](assets/01-console-home.png)

### 2. 客户对话：自动加载档案与待办

登录后 Agent 主动列出客户名下订单，用户可点选订单或直接描述问题。

![对话首页](assets/02-chat-loggedin.png)

### 3. 政策问答：回答有据可依

用户问“屏幕坏了能换吗”，系统混合检索政策与保修文档，按签收天数、保修期给出分层答案，并标注依据来源。

![政策问答](assets/06-policy-qa.png)

### 4. 订单查询：状态与物流轨迹实时查证

用户问“帮我查一下 WA10000192 到哪了”，Agent 查订单与物流轨迹，发现 475 小时无更新后判定疑似漏发并发起查件单。

![订单查询](assets/07-order-query.png)

### 5. 退款流程：模型只发起决策，引擎执行写库

用户要求退未发货订单，Agent 先说明政策与时效并提供快捷操作；点击“确认退款”后由确定性流程引擎生成退款单号 `RF20261207051421173`，全程可审计。

![退款流程](assets/08-refund-flow.png)

### 6. 越权防护：资源归属校验

客户 C2032 登录后要求退款客户 C2031 的订单 `WA10000192`：Agent 不会透露该订单是否存在，只提示“没有在您名下找到这笔订单”，并引导从本人订单列表选择。接口层同样按资源归属校验，越权请求统一返回 403，避免探测资源存在性。

![越权防护](assets/09-unauthorized.png)

### 7. 可观测性：评测工作台与 SSE 事件流

同一条 SSE 流逐事件推送 `route → memory_sync → tool → delta → answer → done`，工作台同步展示意图、grounded 标志、任务图、工具参数与 Token 成本，实现一次对话全链路可回放。

| 事件 | 含义 | 截图可见细节 |
|---|---|---|
| `route` | 规则路由命中 `policy_qa`，0 Token | `conf=0.7 method=rule` |
| `memory_sync` | 读前记忆校验 | 自动载入 4 笔订单号 |
| `tool` | Function Calling 执行 | `search_knowledge` 9ms、`query_logistics` 12ms |
| `delta` / `answer` | 流式输出与最终答案 | 累计 189 字 |
| `done` | 收尾与成本结算 | `grounded=true`，5580 tokens / ¥0.011 |

右侧「数据库 / 链路」双面板，中间可**拖动分隔条调节高度**（双击恢复默认）。

**数据库面板**按用途分为四个视图，覆盖一次对话的全部可观测数据：

| Tab | 内容 | 演示 |
|---|---|---|
| 状态 | 意图与置信度、`grounded` 标志、路由槽位、确定性流程步骤、幂等键、流程场景 | 退款流程产生 `flow_run_id` 与 `flow:refund:WA10000192` 幂等键，4 个步骤全部 `done` |
| 业务数据 | 本轮工具调用、引用证据、检索命中（`doc_id` / 分数 / 分块原文） | 物流问题命中 `query_logistics`，召回 5 篇政策与企业文档 |
| 坐席视图 | 客户信号、案件摘要、本轮工具调用链、数据契约 | 投诉场景识别“不满情绪”，建议转人工，并展示水位线校验 |
| 会话状态 | `trace_id`、会话记忆、承诺台账与挂起态 | 跨轮记忆与未兑现承诺可逐项核对 |

![数据库 · 状态](assets/11-db-state.png)

![数据库 · 业务数据](assets/12-db-business.png)

![数据库 · 坐席视图](assets/13-db-agent.png)

![数据库 · 会话状态](assets/14-db-session.png)

**链路面板**提供「载入审计」：拉取最近 30 条 trace，点击任意条目即可回放该轮对话与决策，用于问题复现与回归核对。

![载入审计](assets/15-trace-audit.png)

![审计回放](assets/16-trace-replay.png)

![SSE 事件流细节](assets/05-observability-sse.png)

---

<a id="highlights"></a>

## ✨ 项目亮点

- **模型与执行解耦，资金操作确定性执行**
  Agent 只能发起 `start_flow(kind=...)`，退款/改址/建单/补发由 13 类配置化 playbook 场景执行，写操作白名单、幂等键唯一索引、行锁与逐步审计保证不重复打款、不越权操作。

- **Context Engineering：把状态变成可注入的上下文**
  挂起诉求、未兑现承诺台账、不满信号与工单回执按会话状态动态注入提示词；结构化挂起加检查点恢复实现跨轮记忆与断点续跑，崩溃恢复不重放工具。

- **RAG 面向两种查询分布**
  pgvector 语义检索 + PostgreSQL 全文检索 + RRF 融合，覆盖“退款多久到账”这类语义问题和订单号、政策编号这类精确 token；意图级查询改写解决用户词表与政策词表的词汇鸿沟；文档级去重与政策优先级解决长文档分块挤占和企业文档压住内置政策的问题。

- **三层 Agent 评测体系**
  规则断言（Golden Set）管事实层，LLM-as-a-Judge 管语义层，意图回归管路由层；Bad Case 一键回流 Golden Set 构建评测飞轮，自动候选检测、人工确认、CI 回归与 readiness 门控形成防复发闭环。

- **生产级可靠性**
  数据库租约锁实现跨进程会话单飞，备用模型自动降级、瞬时网络错误退避重试、SSE 事件总线解耦慢消费者，8 项生产就绪自检覆盖鉴权、锁、时区、对账与回归状态。

- **规范化分层架构**
  HTTP 层按「请求模型 / 鉴权 / SSE / 领域服务 / 路由域 / 应用工厂」拆分，43 个端点按业务域归入 6 个路由模块；配置清单集中声明 23 项环境变量，密钥默认脱敏；26 项测试覆盖 API 契约、鉴权边界、状态机、检索指标与适配器，GitHub Actions 自动跑测试与 lint。

---

<a id="architecture"></a>

## 🏗️ 系统架构

![系统架构](docs/queryweave-architecture.svg)

| 层 | 职责 | 关键模块 |
|---|---|---|
| 前端控制台 | 单文件 React 风格 HTML，对话 + 评测双视图、SSE 渲染 | `api_fast/static/index.html` |
| FastAPI 接入层 | 登录鉴权、资源归属校验、JSON/SSE 双通道、只读审计端点 | `api_fast/app.py` |
| Agentic Workflow | 意图路由、锚定恢复、ReAct 工具循环、确定性流程引擎、输出守卫 | `customer_service/workflow.py`、`agent_loop.py`、`flows.py` |
| 工具 / 模型 / 存储 | 14 个 Function Calling 工具、混合 RAG、PostgreSQL、LLM 降级链、评测飞轮 | `agent/tools/customer_service.py`、`retrieval.py`、`db.py`、`eval/` |

一次典型对话链路：

```
用户消息 → FastAPI 鉴权与归属校验 → 会话租约锁 → 意图路由（规则优先/LLM 兜底）
→ 上下文组装（承诺/信号/回执注入）→ Agent 工具循环 → 确定性流程引擎（写操作）
→ RAG 检索与证据注入 → 输出守卫 → SSE 事件流 → 审计落库
```

---

<a id="tech-stack"></a>

## 🛠️ 技术栈

| 模块 | 技术 | 作用 |
|---|---|---|
| 后端 | Python 3.11+ / FastAPI / Pydantic | 对话接口、鉴权、只读审计端点 |
| Agent | Function Calling / ReAct / Workflow 编排 | 工具调用、决策与执行分离 |
| 上下文 | Context Engineering / 检查点恢复 | 动态提示词注入、跨轮记忆与断点续跑 |
| 检索 | pgvector + PostgreSQL tsvector / RRF | 混合召回、查询改写、文档去重与优先级 |
| 存储 | PostgreSQL + pgvector / SQLAlchemy | 业务单据、会话记忆、租约锁、幂等键、审计轨迹 |
| 流式 | SSE / sse-starlette | 路由、工具、delta、答案事件级推送 |
| 评测 | Golden Set / LLM-as-a-Judge / Bad Case 回流 | 事实层、语义层与防复发回归 |
| 可靠性 | DB 租约锁 / 幂等键 / 备用模型降级 | 会话单飞、防重复、容错 |

---

<a id="quick-start"></a>

## 🚀 快速开始

### 1. 环境要求

- Python `>= 3.11`
- PostgreSQL 14+，并安装 `vector` 扩展
- 一个 OpenAI 兼容的 LLM Provider（用于对话与评测）

### 2. 安装依赖

```bash
git clone https://github.com/<your-name>/queryweave.git
cd queryweave
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 3. 准备数据库

```bash
createdb queryweave_biz
psql queryweave_biz -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 4. 配置模型

将 OpenAI 兼容的模型配置放到 `~/.queryweave/config.json`，结构与 nanobot 的配置一致：

```json
{
  "agents": { "defaults": { "model": "your-model" } },
  "modelPresets": {
    "your-model": { "model": "your-model-id", "provider": "your-provider" }
  },
  "providers": {
    "your-provider": {
      "apiKey": "sk-...",
      "apiBase": "https://your-provider.example/v1"
    }
  }
}
```

拷贝环境变量模板并按实际情况调整：

```bash
cp .env.example .env
```

### 5. 启动服务

```bash
python -m queryweave.api_fast
```

- `POST /v1/chat/turns`：同步对话
- `POST /v1/chat/turns/stream`：SSE 流式对话
- `GET /v1/eval/bad-cases`：已确认的回归金标集
- `GET /v1/ops/readiness`：生产就绪自检

### 6. 跑评测

```bash
# 检索评测（raw / expanded × Recall@1/3/5、MRR、nDCG）
python -m queryweave.customer_service.eval.retrieval_metrics

# Golden Set 规则断言
python -m queryweave.customer_service.eval.runner C 51 3

# LLM-as-a-Judge 语义评审
python -m queryweave.customer_service.eval.judge

# Bad Case 回归（CI 可调用）
python -m queryweave.customer_service.eval.runner badcases 100 2
```

---

<a id="evaluation"></a>

## 📊 Agent 评测

### 评测分层

| 层 | 方法 | 覆盖 |
|---|---|---|
| 事实层 | Golden Set 规则断言 | 意图、工具调用、政策依据、违禁承诺、grounded |
| 语义层 | LLM-as-a-Judge | 忠实度、合规性、帮助性；支持独立 judge 模型 |
| 路由层 | 真实客服话术意图回归 | 480 条 Bitext 公开话术，7 类意图 |
| 检索层 | Recall@k / MRR@k / nDCG@k | 135 条查询，含错别字与口语化鲁棒用例 |

### 检索评测结果

135 条查询（117 条常规 + 18 条鲁棒性用例），文档级去重与政策优先级修复后：

| 指标 | raw（用户原话） | expanded（查询改写后） |
|---|---|---|
| Recall@1 | 61.5% | **85.2%** |
| Recall@3 | 81.5% | **97.8%** |
| Recall@5 | 87.4% | **100%** |
| MRR@5 | — | **0.93** |

> 数字可通过 `python -m queryweave.customer_service.eval.retrieval_metrics` 复现；数据库种子数据版本不同会有小幅波动。

### Bad Case 飞轮

```
结构化信号自动检测候选 → 人工确认转金标（状态 confirmed）
→ 修复并标记 fix_version → CI 跑 badcases 回归 → 回写 regression 结果
→ 回归通过自动闭环；失败项由 readiness 自检拦截发布
```

---

<a id="structure"></a>

## 📁 项目结构

```
queryweave/
├── queryweave/
│   ├── api/                       # HTTP API 层（标准分层）
│   │   ├── app.py                 # 应用工厂：组装 6 个路由域
│   │   ├── schemas.py             # Pydantic 请求模型
│   │   ├── security.py            # 三层鉴权：认证 / 管理员 / 资源归属
│   │   ├── sse.py                 # SSE 事件总线与会话单飞
│   │   ├── badcases.py            # Bad Case 领域服务
│   │   └── routes/                # chat / auth / flows / tickets / badcases / observability
│   ├── api_fast/                  # 兼容入口 + 单文件控制台
│   │   ├── app.py                 # 兼容 shim（真实实现在 api/app.py）
│   │   ├── static/index.html      # 对话 + 评测双视图控制台
│   │   └── __main__.py            # python -m queryweave.api_fast
│   ├── config.py                  # 配置清单（23 项环境变量，密钥脱敏快照）
│   ├── agent/tools/
│   │   ├── customer_service.py    # 14 个业务工具（Function Calling）
│   │   └── base.py                # Tool / ToolResult 抽象
│   └── customer_service/
│       ├── workflow.py            # 一轮对话总编排
│       ├── agent_loop.py          # ReAct 工具循环与上下文组装
│       ├── flows.py / playbook.py # 确定性流程引擎与 13 类场景
│       ├── fulfillment.py         # 查件状态机与履约单据
│       ├── retrieval.py / embedding.py  # 混合 RAG
│       ├── models.py / db.py      # 业务表、幂等键与会话记忆
│       ├── auth.py / leases.py    # 验证码登录、数据库租约锁
│       ├── eval/                  # Golden Set / Judge / 检索 / 飞轮 runner
│       └── kb_docs/               # 政策知识库文档
├── data/public/                   # 公开数据集与来源说明
├── docs/
│   ├── DESIGN.md                  # 顶层设计：职责边界、Agent Loop、评测体系
│   ├── ENGINEERING_NOTES.md       # 工程笔记：问题 → 根因 → 方案 → 验证
│   └── queryweave-architecture.svg
├── scripts/fetch_public_data.py   # 公开数据拉取与署名
├── tests/
│   ├── test_api_contract.py       # 44 端点与 OpenAPI 契约
│   ├── test_security.py           # 鉴权边界
│   ├── test_badcase_flywheel.py   # 状态机与结构化断言
│   ├── test_retrieval.py          # 检索评测指标
│   └── test_cs_adapters_contract.py
├── .github/workflows/ci.yml       # pytest + 契约 + 评测 + lint
├── pyproject.toml
└── README.md
```

---

<a id="limitations"></a>

## 🚧 能力边界

这是一个面向学习与简历展示的完整工程闭环，但仍有明确边界：

- 外部承运商/退款适配器是 stub，未接真实支付或物流网关；
- 退货侧状态机未完全实现，目前聚焦查件、退款、改址、补发、工单等主链路；
- LLM-as-a-Judge 默认自评模式，生产建议配置独立 `NANOBOT_CS_JUDGE_MODEL`；
- 演示数据来自公开数据集，非真实客户隐私；数据许可见 [`data/public/SOURCES.md`](data/public/SOURCES.md)。

生产部署前请务必设置 `NANOBOT_CS_DEV_MODE=0`、替换 `NANOBOT_CS_AUTH_SECRET` 与 `NANOBOT_CS_ADMIN_TOKEN`，并按需配置限流与监控。

---

## 📄 数据与许可

- 项目代码：MIT License，详见 [`LICENSE`](LICENSE)；对上游 nanobot 的复用遵循其 MIT 许可，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 公开数据集：Bitext 为 CC BY-NC-SA 4.0，ITIL 参考为 CC BY-SA 4.0，客服工单集为非商业研究使用；完整署名与来源见 [`data/public/SOURCES.md`](data/public/SOURCES.md)。**商用前请重新评估许可。**

---

## ⭐ Star History

如果这个项目对你有帮助，欢迎 Star ⭐。
