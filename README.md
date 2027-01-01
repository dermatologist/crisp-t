# 🔍 CRISP-T (Sense-making from Text and Numbers!)

[![Release](https://img.shields.io/github/v/release/dermatologist/crisp-t)](https://img.shields.io/github/v/release/dermatologist/crisp-t)
[![Build status](https://img.shields.io/github/actions/workflow/status/dermatologist/crisp-t/pytest.yml?branch=develop)](https://github.com/dermatologist/crisp-t/actions/workflows/pytest.yml?query=branch%3Adevelop)
[![codecov](https://codecov.io/gh/dermatologist/crisp-t/branch/develop/graph/badge.svg)](https://codecov.io/gh/dermatologist/crisp-t)
[![Commit activity](https://img.shields.io/github/commit-activity/m/dermatologist/crisp-t)](https://img.shields.io/github/commit-activity/m/dermatologist/crisp-t)
[![License](https://img.shields.io/github/license/dermatologist/crisp-t)](https://img.shields.io/github/license/dermatologist/crisp-t)
[![Downloads](https://img.shields.io/pypi/dm/crisp-t)](https://pypi.org/project/crisp-t)
[![Wiki](https://img.shields.io/badge/CRISP-wiki-demo)](https://github.com/dermatologist/crisp-t/wiki)
[![Documentation](https://badgen.net/badge/icon/documentation?icon=libraries&label)](https://dermatologist.github.io/crisp-t/)

<!-- CRISP reference -->

> ✨ **TL;DR** CRISP-T is a method and a toolkit for mixed-data (text + numeric) [vibe analytics](https://sloanreview.mit.edu/article/vibe-analytics-vibe-codings-new-cousin-unlocks-insights/).

💡 **Quick Start**: `npx skills add dermatologist/crisp-t@crisp-cli`, [Download this or a dataset of your choice](https://www.kaggle.com/datasets/schmoyote/coffee-reviews-dataset?select=simplified_coffee.csv), and try a prompt like 👇 in your vibe analytics platform such as [Claude Desktop](https://claude.ai/) or [Google Antigravity](https://antigravity.google/). 

> Import the csv file from ./downloads folder using the crisp-cli skill with “review” as the text column. Do a comprehensive analysis, integrating both its numeric and textual features, and show the key patterns, relationships, and insights that emerge.

💡 Tip: If you are unsure about skill installation, paste this URL: `https://raw.githubusercontent.com/dermatologist/crisp-t/refs/heads/develop/.agents/skills/crisp-cli/SKILL.md` into your chat window before submitting the prompt as in the example above.

## 🧠 Version 3: Human-AI Sense-Making

CRISP-T 3.1 is a **true human-AI collaboration system**. AI and human researchers work in the same traceable reasoning record: AI may propose evidence, alternatives, interpretations, confidence assessments, joint displays, and theory paths, while humans review assumptions and make protected decisions.

A human-only workflow remains possible through the CLI and Python API, but a human-AI workflow is recommended. It combines researcher judgement with AI-assisted retrieval, coding, comparison, and lineage without presenting AI output as an approved conclusion.

The result is not only a set of findings. It is an inspectable record of assumptions, evidence, interpretations, contradictions, confidence, decisions, and theory.

## 📚 Theoretical Background

CRISP-T is grounded in mixed-methods integration and interpretive qualitative research. It treats text and numeric data as complementary evidence streams, with explicit units, linkage rules, integration status, alternative explanations, and source provenance.

The Epistemic Provenance Layer adds an EPL record to the existing corpus. Computational outputs remain proposals until researchers review them in context. Mixed-method convergence, complementarity, divergence, expansion, explanation, sampling, and unresolved evidence can then be documented rather than implied by a chart or coefficient.

Learn more in [EPL documentation](docs/EPL.md), [MCP documentation](docs/MCP_SERVER.md).

## 👩 Human Workflow

👉 **[CLI Cheatsheet](docs/cheatsheet.md)** | **[Demo & Examples](docs/DEMO.md)** | **[Documentation](https://dermatologist.github.io/crisp-t/)** | **[Kaggle](https://www.kaggle.com/code/beapen/crisp-t-demo/notebook)**

<p align="center">
  <img src="https://github.com/dermatologist/crisp-t/blob/develop/notes/crisp-logo.jpg" />
</p>

Give us a star ⭐️ if you find this useful!

## 📖 Introduction

**Qualitative research** focuses on collecting and analyzing textual data to explore complex phenomena. While qualitative and quantitative data are often used together, there is **no standard method for combining them.**

**CRISP-T** integrates **textual data** (interview transcripts, field notes) and **numeric data** (surveys, demographics) into a unified corpus. It allows researchers to:

- Perform **INDUCTIVE analysis** (finding patterns).
- **Triangulate findings** by linking text topics to numeric trends.
- Use **Semantic Search** to find relevant literature or code documents.
- Leverage **GenAI** through our MCP server for agentic analysis.

### Key Features

- 🤝 **Human-AI collaboration** - AI proposes; humans review and decide protected transitions.
- 🧭 **Traceable reasoning** - Evidence, alternatives, confidence, decisions, and lineage stay connected.
- 🔎 **Mixed-data analysis** - Combine text, structured numeric data, metadata, and source-linked findings.
- 🧩 **Joint displays** - Compare qualitative and numeric streams with explicit integration status.
- 🤖 **MCP ready** - AI coding, research, and agent platforms can use the CRISP-T tool server.
- 🛠️ **Skill-first workflow** - Install the `crisp-cli` skill; no separate agent setup is required for supported platforms.
- 📖 **Interpretivist approach** - Designed for sense-making, not prediction alone.
- 🔓 **Open source** - GPL-3.0 License.

### The CRISP tools may also be useful for:

- ⭕ Automated interview **coding dictionary** generation.
- ⭕ Semantically filtering journal articles for **literature review**.
- ⭕ Generating **visualizations** for qualitative (e.g. word cloud) and quantitative (e.g. [TDABM](https://github.com/dermatologist/crisp-t/wiki/Topological-Data-Analysis)) data.
- ⭕ Many other ….

### CRISP is ❌ **NOT** for:

- ❌ Multimodal prediction. [Use this instead!](https://github.com/dermatologist/kedro-multimodal)
- ❌ [Sequential mixed methods research,](https://us.sagepub.com/sites/default/files/upm-assets/106361_book_item_106361.pdf) where qualitative and quantitative data are collected and analyzed in separate phases.
- ❌ Convergent parallel mixed method designs where qualitative and quantitative data are collected simultaneously but analyzed separately.

---

## ⚡ Installation

**Recommended: install the agent skill.** This is all that is required for a skill-assisted human-AI workflow:

```bash
npx skills add dermatologist/crisp-t@crisp-cli
```

For direct CLI, Python, or development use, install the package:

```bash
pip install crisp-t
```

**Recommended (for Machine Learning features):**

```bash
pip install crisp-t[ml]
```

**Optional (for XGBoost):**

```bash
pip install crisp-t[xg]
# Mac users: brew install libomp
```

**Optional (for Web UI with Copilot SDK):**

```bash
pip install crisp-t[ml,copilot]
# Also requires GitHub Copilot CLI: https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli
```

---

## 🚀 Usage

A normal workflow can begin with the installed skill and a prompt. CRISP-T also provides four CLI entry points for direct use. **See the [CLI Cheatsheet](docs/cheatsheet.md) for a full list of commands.**

### 1. `crisp` (Analysis)

The main tool for data import and analysis.

- **Import Data:** `crisp --source ./data --out ./corpus`
- **Analyze Text:** `crisp --inp ./corpus --topics --sentiment`
- **Analyze Numbers:** `crisp --inp ./corpus --kmeans --regression`

### 2. `crispviz` (Visualization)

Generates charts and graphs from your analysis.

- **Word Cloud:** `crispviz --inp ./corpus --wordcloud --out ./viz`
- **Interactive Topics:** `crispviz --inp ./corpus --ldavis --out ./viz`

### 3. `crispt` (Corpus Toolkit)

Manages corpus structure and detailed queries.

- **Semantic Search:** `crispt --inp ./corpus --semantic "query" --num 5`
- **Metadata:** `crispt --inp ./corpus --meta "project=phase1"`

### 4. `crisp-epl` (Epistemic Provenance)

Build an inspectable evidence-to-theory record around existing CRISP-T analysis.

- **Inspect:** `crisp-epl --inp ./corpus --format json list`
- **Validate:** `crisp-epl --inp ./corpus validate`
- **Propose:** `crisp-epl --inp ./corpus propose-inference --actor researcher-001 --title "Care pattern" --summary "Pattern summary" --statement "Care predicts satisfaction" --save ./corpus`
- **Human approval:** `crisp-epl --inp ./corpus approve INF-001 --actor researcher-001 --action activate --rationale "Evidence reviewed" --save ./corpus`
- **Export lineage:** `crisp-epl --inp ./corpus graph-export --format json --out ./epl.json`

See [EPL documentation](docs/EPL.md). Actor IDs are traceability claims, and MCP proposals never perform protected approval.

### 5. `crisp-ui` (Web UI - NEW!)

Browser-based interface powered by GitHub Copilot SDK.

- **[Install the Copilot CLI](https://github.com/features/copilot/cli)**
- **Start Web Server:** `crisp-ui`
- **Custom Port:** `crisp-ui --port 8080`
- **Open browser to:** `http://127.0.0.1:5000`

<p align="center">
  <img src="https://github.com/dermatologist/crisp-t/blob/develop/notes/crisp-webui.jpg" />
</p>

**📖 See [Web UI Documentation](docs/ui.md) for detailed instructions.**

👉 **[View the Step-by-Step Demo](docs/DEMO.md)**

---

## 🤖 MCP Server (Agentic AI)

CRISP-T supports MCP tools for corpus operations, evidence, joint displays, lineage, confidence, and theory-path proposals. MCP agents can analyze and propose, but they cannot approve or reject protected EPL transitions.

Start the server with:

```bash
crisp-mcp
```

The repository configuration at [.vscode/mcp.json](.vscode/mcp.json) supports VS Code and compatible MCP clients. Claude Desktop and other clients can use the same stdio server configuration. See [MCP documentation](docs/MCP_SERVER.md).

---

## 🧰 Skills (Agentic AI)

Install CRISP-T as a skill for VS Code, Claude Desktop, Google Antigravity, or another compatible AI platform:

```bash
npx skills add dermatologist/crisp-t@crisp-cli
```

This one command provides the recommended human-AI CRISP-T workflow. MCP support remains available for platforms that prefer direct tool access.

**📖 [CRISP-T CLI skill](/.agents/skills/crisp-cli/SKILL.md) · [CRISP-T MCP skill](/.agents/skills/crisp-mcp/SKILL.md)**

---

## 🤖 Web UI using GitHub Copilot SDK (Agentic AI)

See the `crisp-ui` usage section above.

---

## 💬 Teams & Slack Integration (WIP)

CRISP-T can be used directly from **Microsoft Teams** and **Slack** via a bot built with the [Chat SDK](https://www.npmjs.com/package/chat) (`@chat-adapter/teams` + `@chat-adapter/slack`).

**📖 Full setup guide: [docs/integration.md](docs/integration.md)**

---

### Data model

[![crisp-t](https://github.com/dermatologist/crisp-t/blob/develop/notes/arch.drawio.svg)](https://github.com/dermatologist/crisp-t/blob/develop/notes/arch.drawio.svg)

---

## 📚 Documentation & References

- **[CLI Cheatsheet](docs/cheatsheet.md)**
- **[Demo / Tutorial](docs/DEMO.md)**
- [Full Documentation](https://dermatologist.github.io/crisp-t/)

## 🤝 Collaborate

CRISP-T is open to contributions in mixed-methods methodology, EPL implementation, MCP workflows, documentation, examples, accessibility, and research validation.

- Review the [Contributing Guide](CONTRIBUTING.md).
- Open a [GitHub issue](https://github.com/dermatologist/crisp-t/issues) for bugs or feature ideas.
- Share methods, datasets, examples, and critiques that improve the evidence-to-theory workflow.
- Contact the maintainers to discuss research or implementation collaboration.

- **License:** GPL-3.0
- **Author:** [Bell Eapen](https://nuchange.ca) ([UIS](https://www.uis.edu/directory/bell-punneliparambil-eapen))| [Contact](https://nuchange.ca/contact)
- **Social:** [![Twitter Follow](https://img.shields.io/twitter/follow/beapen?style=social)](https://twitter.com/beapen)

First presented at [ICIS 2025](https://aisel.aisnet.org/treos_icis2025/25/).
