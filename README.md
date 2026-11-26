# CryptoBrief Agent

[![Release v0.3.0a2](https://img.shields.io/badge/release-v0.3.0a2%20prerelease-f0b90b?style=flat-square)](https://github.com/Misaka066/cryptobrief-agent/releases/tag/v0.3.0a2)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-informational?style=flat-square)](#从源码运行)
[![Platforms: Windows x64 | macOS arm64](https://img.shields.io/badge/platforms-Windows%20x64%20%7C%20macOS%20arm64-lightgrey?style=flat-square)](#快速下载与首次使用)

**Local AI crypto research desktop app (read-only, no trading)** — evidence-verified market reports for Binance / OKX and independent regulatory or macro topic research.

运行在本机的开源加密研究桌面助手（**只分析，不下单**）：输入币种即可一键生成附带行情快照、技术指标与原文出处的市场研报；也可指定任意监管、宏观或行业话题开展持续追踪。*原名 Binance Agent，当前版本 Python 包名 `binance_agent` 与 `0.3.0a2` 发布包文件名暂保持兼容。*

[快速下载](#快速下载与首次使用) · [核心能力](#核心能力) · [研究方式](#两种研究方式与连续工作流) · [模型与数据源](#模型搜索与数据源配置) · [从源码运行](#从源码运行) · [English Summary](#english-summary)

![指定话题与已保存研报（合成演示）](docs/images/topic-preview.jpg)

---

## 快速下载与首次使用

最新预览版 **`0.3.0a2`**（[GitHub Releases](https://github.com/Misaka066/cryptobrief-agent/releases/tag/v0.3.0a2) · [版本说明](docs/releases/v0.3.0a2.md)）面向 **Windows x64** 与 **macOS Apple Silicon arm64** 提供打包分发，与同提交源码、`candidate.json` 及 `SHA256SUMS` 同步发布；仅以已发布 Release 为可下载版本。

1. **下载与启动**：
   - **Windows x64**：下载 `binance-agent-0.3.0a2-windows-x64-unsigned.zip`，解压后保持整个目录完整，运行 `binance-agent.exe`（需系统自带 WebView2 Runtime）。
   - **macOS Apple Silicon (`arm64`)**：下载 `binance-agent-0.3.0a2-macos-arm64-unsigned.zip`，解压后将 `.app` 移至 `/Applications` 再打开。
2. **连接模型或离线体验**：
   - 打开 **设置 → 模型连接**，填写兼容 OpenAI 接口的服务地址、密钥与模型名称并保存；
   - 也可直接点击 **查看示例研报**，离线体验明确标注的合成报告（不联网、不消耗模型额度）。
3. **开始研究**：在 **市场研报** 选择交易对与市场即可一键生成；切换到 **指定话题** 可填写任意问题（不填币种即可作为独立宏观/监管专题）。

> **安全与兼容提示**：`0.3.0a2` 为**未签名 / macOS 未公证**的预览包。请核对发布来源与 `SHA256SUMS`，按系统针对单个应用的提示确认放行，切勿关闭全局系统防护。不声明 Intel Mac 或 Windows ARM 支持；安装、打包细节及验证范围见[打包文档](docs/packaging.md)与[发布说明](docs/releases/v0.3.0a2.md)。

---

## 核心能力

- **只读研究，零交易权限**：绝不接入账户资产、API 下单、仓位或提现权限；所有报告仅供研究参考，观察/不行动结论不会生成虚构交易价位。
- **行情与官方原文强核验**：市场研报强制保留行情快照与四周期闭合 K 线指标；资讯结论均回溯至已读取正文、原文摘录及来源 URL/时间。**证据不足时如实降级**，不用模型记忆冒充刚检索到的证据。
- **双交易所实盘入口与区域容错**：现货默认使用 `data-api.binance.vision`（含实时成交 WebSocket），并支持显式切换至 **OKX**（现货与永续合约，含资金费率、持仓量与多空比）；遇到 Binance 区域 `HTTP 451` 时返回显式切换提示与桌面一键切换，不静默混替市场。
- **官方公告零 LLM 预筛与专题跨年锚定**：自动过滤抓回文本中的无关邻近公告及公关编号头（`Release Number ...` / `FOR IMMEDIATE RELEASE`），支持无币种独立专题（Binance 不通不阻断），修正了跨年日期检索偏移并在综合核验失败时保留已核验原文事实。
- **推理强度可选与多供应商回退开关**：支持为模型端点配置 `reasoning_effort`（`none` / `low` / `medium` / `high`，默认 `medium`），不兼容端点的 HTTP 400 自动写入缓存并无参降级重试；支持配置多个端点并通过后备开关开启跨供应商自动回退。
- **活跃计时预算与网络诊断**：限速/冷却退避（7 次指数退避）暂停 600 秒活跃计时器并辅以 3600 秒墙钟上限，支持会话级调用指纹去重、中断续跑与内置只读连通性/代理诊断（`GET /diagnostics/network`）。
- **本地优先与隐私边界**：仅绑定本机 `loopback`（校验 `Host`/`Origin`/`Sec-Fetch-Site`），密钥写入系统本机密钥存储，研报历史与证据保存在本地应用目录。

---

## 两种研究方式与连续工作流

| 方式 | 你提供什么 | 输出内容 |
| --- | --- | --- |
| **市场研报（默认）** | 币种（如 `BTCUSDT`）、现货或合约；无需问题 | 市场快照、多周期技术读数、条件性建议、主要依据、风险与重评估条件 |
| **关联币种专题** | 研究问题 + 关联资产与市场 | 优先回答具体问题，并结合该资产上下文给出依据与缺口 |
| **独立专题** | 研究问题（无需选择币种或市场） | 监管、政策、宏观或行业事件结论、已核验原文依据及待核实事项 |

**会话与产物控制**：
- **新建 / 更新 / 追问**：各保留独立语义，切换入口保留各自草稿且不会把专题问题带入市场研报。
- **运行中补充 & 中断恢复**：允许向正在运行的轮次补充问题（区分“已接收/已纳入”）；中断任务可沿用已用预算继续恢复，不重置上限。
- **历史回看与本地导出**：全部轮次与证据自动存档；“复制研报”与“保存 Markdown”直接导出当前查看版本，不再触发额外模型调用，系统取消保存不写入文件。

---

## 模型、搜索与数据源配置

- **模型推理强度（`reasoning_effort`）**：默认为 `medium`。在多智能体长研究链路下，若上游模型吐字较慢并接近每轮 600 秒活跃时限，可在 **设置 → 模型连接** 下调为 `low` 或 `none`（关闭思考）以提升完成速度。
- **多供应商自动回退**：默认配置仅包含单个端点；如需容灾，请在设置中添加第 2 个供应商端点并勾选 **“允许作为后备供应商自动回退”**，主端点不可用时将按候选链自动切换。
- **资讯与可选搜索**：公共资讯、监管 RSS（SEC / CFTC / 美联储等）与免费数据源默认可用，Tavily 搜索及各类新闻 API 密钥均为可选项；单源失败时保留其他已获取资料并在报告中标明实际覆盖与缺口。

---

## 从源码运行

需要 **Python 3.10–3.12** 与 **uv**（桌面 GUI 依赖按当前平台安装）：

```bash
git clone https://github.com/Misaka066/cryptobrief-agent.git
cd cryptobrief-agent
uv sync --frozen --extra desktop --extra dev
uv run --frozen python -m binance_agent
```

仅使用完全离线、不消耗任何模型额度的合成演示场景：

```bash
uv run --frozen python -m binance_agent --profile demo
```

### 相关文档

| 文档 | 内容说明 |
| --- | --- |
| [开发者文档](docs/development.md) | 本地测试、静态检查（Ruff / mypy / pytest）、评测 CLI 与开发演示 |
| [系统架构](docs/research/architecture.md) | 图编排节点、证据核验边界与多智能体数据流 |
| [产品约定](PRODUCT.md) / [界面约定](DESIGN.md) | 交互边界、信息层级与桌面端设计规范 |
| [密钥与安全边界](docs/secrets.md) / [排障手册](docs/debugging.md) | 本地凭证存储、代理规则与常见故障排查 |
| [更新日志](CHANGELOG.md) / [发布计划](docs/release-plan.md) | 版本演进记录与双平台打包交付状态 |

---

## 参与、许可与免责声明

- **开源许可**：项目源码采用 [MIT](LICENSE) 许可；[第三方许可清单](packaging/licenses/sources.json) 随发行包一并提供补充许可正文与来源说明（第三方网页正文不因抓取而获得再分发授权）。
- **贡献与漏洞反馈**：欢迎查阅 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)。
- **免责声明**：本工具仅供信息梳理与研究辅助，**不构成任何投资建议**。外部数据源与网页随时可能缺失、延迟或出错，模型归纳与核验亦存在失败可能；项目不承诺任何准确率、胜率、收益或量化优势，也不接入任何实盘交易权限。

---

## English Summary

**CryptoBrief Agent** *(formerly Binance Agent; internal Python package `binance_agent` kept for compatibility)* is a **local-first, read-only AI crypto research desktop app** built with Python, FastAPI, LangGraph, and pywebview.

- **No trading, no custody**: Generates structured **Market Reports** (Binance Vision spot & OKX spot/perpetual snapshots, multi-timeframe TA indicators, risk warnings) and **Topic Research** (regulatory/macro/industry questions with or without an asset scope).
- **Evidence-verified outputs**: Separates raw snapshot/source documents from LLM summaries, attaches source URLs/timestamps and exact quotes, screens out irrelevant official notices before per-article LLM calls, and honestly reports *insufficient evidence* instead of fabricating claims or price levels.
- **Configurable reasoning & resilience**: Supports per-endpoint `reasoning_effort` (`none`, `low`, `medium`, `high`; default `medium` with automatic HTTP 400 fallback), multi-provider fallback opt-in, active-time budget tracking (excluding backoff waits), session call deduplication, and read-only network diagnostics (`GET /diagnostics/network`).
- **Get started**: Download the unsigned `v0.3.0a2` Windows x64 / macOS arm64 preview from [Releases](https://github.com/Misaka066/cryptobrief-agent/releases/tag/v0.3.0a2), or run from source via `uv sync --frozen --extra desktop --extra dev && uv run --frozen python -m binance_agent`.
