<div align="center">

<a name="paper-title"><img src="figs/zevo-paper-title.svg" alt="From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo" width="100%"></a>

<a href="https://zevoai.dev"><img src="figs/intro.gif" alt="Zevo wordmark with three orange dots orbiting the letters" width="100%"></a>

</div>

<p align="center">
  <img align="texttop" src="figs/icons/arxiv.svg" width="40" alt="">&nbsp;<a href="https://arxiv.org/pdf/2612.22933">Paper</a>&ensp;
  🌐&nbsp;<a href="https://zevoai.dev/">Website</a>&ensp;
  <img align="texttop" src="figs/icons/zevo.svg" width="19" alt="">&nbsp;<a href="https://console.zevoai.dev/">Platform</a>&ensp;
  <img align="texttop" src="figs/icons/huggingface.svg" width="19" alt="">&nbsp;<a href="https://huggingface.co/collections/Zesearch/zevo">Models</a>&ensp;
  <img align="texttop" src="figs/icons/evaluation.svg" width="19" alt="">&nbsp;<a href="https://zevoai.dev/results/">Evaluation</a>&ensp;
  📽️&nbsp;<a href="https://drive.google.com/file/d/144gsnWVcNxocS2kdkB10TosGteA9R5wm/view?usp=share_link">Slides</a>&ensp;
  <img align="texttop" src="figs/icons/training-trajectory.svg" width="19" alt="">&nbsp;<a href="https://console.zevoai.dev/public">Zevo Trajectories</a>&ensp;
  📖&nbsp;<a href="https://zevoai.dev/docs/">User&nbsp;Manual</a>
</p>

## News

- **12/2026** — Gave a talk about Zevo at the [Empire AI Research Symposium](https://empireai.freshdesk.com/support/solutions/articles/157000378387-inaugural-empire-ai-research-symposium). \[[Slides](https://drive.google.com/file/d/144gsnWVcNxocS2kdkB10TosGteA9R5wm/view?usp=share_link)\]
- **12/2026** — Released the [first version of the Zevo paper](https://arxiv.org/abs/2612.22933v1) on arXiv.
- **12/2026** — The [Zevo online platform](https://console.zevoai.dev) will open to the public soon.
- **09/2026** — Released [Zevo v0.1.0-preview](https://github.com/Zesearch/Zevo/releases/tag/v0.1.0-preview) with the [User Manual](https://zevoai.dev/docs/).
- **08/2026** — Released the [Zevo project website](https://zevoai.dev).

## Table of Contents

- [Overview](#overview)
  - [Zevo Introduction](#zevo-introduction)
  - [OLMo 32B Instruction-Tuning Results](#olmo-32b-instruction-tuning-results)
  - [Overall Results](#overall-results)
- [Agentic Workflow](#agentic-workflow)
- [Zevo Demo](#zevo-demo)
- [Interfaces](#interfaces)
- [Two Dimensions of Control](#two-dimensions-of-control)
  - [Workflow Modes](#workflow-modes)
  - [Levels of Training Autonomy](#levels-of-training-autonomy)
- [Quick Start](#quick-start)
- [Citation](#citation)
- [Team](#team)

## Overview

### Zevo Introduction

Zevo is a multi-agent system for autonomous language model development. Traditional model development requires substantial human effort at every iteration. Researchers select data and training methods, run experiments, evaluate results, and decide what to try next. With Zevo, researchers only need to specify the objective. Zevo handles the remaining steps autonomously and returns an evolved model.

![Human-led model training compared with Zevo](figs/human-vs-zevo.png)

- 🤖 **Autonomous**
  - Zevo plans and runs the complete improvement loop end to end without human intervention after launch.
- 🎯 **Reliable Evaluation**
  - Zevo supports user-defined test sets and metrics, so improvement is measured against each user's objective.
  - Zevo optimizes on validation and keeps the optimization loop schema-isolated from the test set, preventing test-set overfitting.
- ⚖️ **Fair Comparison**
  - Zevo fixes prompts, chat templates, decoding strategies, and inference settings in the baseline round so later score gains reflect model evolution rather than a moving setup.
- 🧠 **Flexible Agent Stack**
  - Zevo supports many model families as agents, including GPT models from OpenAI, Claude models from Anthropic, and the latest open-source models through Amazon Bedrock and OpenRouter.
- ⚡ **Infrastructure-Agnostic**
  - Zevo supports rented cloud GPUs, user-owned Slurm clusters, and dedicated GPU machines.
  - Zevo automatically queues and runs jobs, monitors their status, and reads back the results.
- 🔒 **Secure**
  - Zevo keeps secrets and private run state in the local deployment and provides sandbox mode with explicitly scoped agent permissions.
- 🔍 **Transparent**
  - Zevo records every decision, configuration, dataset, model, prediction, score, log, and artifact. Its interactive web platform makes these records easy to explore, from a run’s score curve to the messages and tool calls behind each agent action.
- ♻️ **Resilient**
  - Zevo uses schema, artifact, and heuristic checks to detect failures, automatically repairs recoverable issues, and safely resumes the workflow.

### OLMo 32B Instruction-Tuning Results

Zevo’s average score across 16 held-out benchmarks was very close to that of Ai2’s human-trained model.

![Starting from OLMo-3-1125-32B at 27.17%, Ai2’s human experts reach 48.37% and the fully automated Zevo 32B Instruct reaches 48.18% across 16 held-out benchmarks.](figs/olmo-32b-comparison.svg)

### Overall Results

The upper panels compare held-out scores with starting models and human-trained references across instruction tuning, math, medicine, and law. The lower panels show how Zevo evaluates improvements and how researchers can inspect a run.

![Figure 1 from the Zevo paper, summarizing results across instruction tuning, math, medicine, and law, alongside the evaluation framework and platform](figs/paper-figure-1.png)

## Agentic Workflow

![Zevo agentic architecture](figs/architecture.gif)

The **Orchestrator** is Zevo's brain: it directs the experiment, interprets results, selects the next direction, and works with each specialized agent through structured turns. Specialized agents do not communicate directly with one another.

The specialized agents include:

- **Infrastructure** — Manages GPU execution, including resource provisioning, job submission, queue monitoring, and cleanup.
- **Data** — Acquires and prepares training and validation data, and creates a test set when needed.
- **Train** — Trains models on the prepared data using either a user-specified or Zevo-selected method.
- **Inference** — Generates structured predictions using the trained model.
- **Evaluation** — Measures validation and held-out test performance deterministically from the generated predictions.
- **Registry** — Records the champion model selected by validation performance and preserves its lineage.

## Zevo Demo

▶️ Click the following image to watch the demo video.

[![Zevo demo](figs/demo-poster.jpg)](https://huggingface.co/datasets/VolleySai/zevo-assets/resolve/main/my-demo.mp4)

## Interfaces

Zevo supports both a CLI and Web UI for launching, monitoring, and inspecting the complete improvement loop.

<p align="center">
  <img src="figs/cli.png" alt="Zevo CLI" width="47%">
  &nbsp;&nbsp;&nbsp;
  <img src="figs/ui.png" alt="Zevo Web UI" width="47%">
  <br><br>
  <strong>Zevo CLI</strong>
  &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;
  <strong>Zevo Web UI</strong>
</p>

## Two Dimensions of Control

Workflow modes define how a run is carried out. Training autonomy defines which training decisions Zevo makes. Each full-loop mode (M2–M4) can be paired with any training autonomy level.

### Workflow Modes

<table width="100%">
  <thead>
    <tr>
      <th width="552" align="left">Mode</th>
      <th width="216" align="center">Workflow Loop</th>
      <th width="216" align="center">Manual hyperparameters</th>
      <th width="216" align="center">Auto evaluation setup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>M1 · Single Stage</strong><br>Run one specialist task.</td>
      <td align="center">✕</td>
      <td align="center">✓</td>
      <td align="center">✕</td>
    </tr>
    <tr>
      <td align="left"><strong>M2 · Customized</strong><br>Set evaluation and execution options.</td>
      <td align="center">✓</td>
      <td align="center">✓</td>
      <td align="center">✕</td>
    </tr>
    <tr>
      <td align="left"><strong>M3 · Standard</strong><br>Set evaluation. Zevo manages execution.</td>
      <td align="center">✓</td>
      <td align="center">✕</td>
      <td align="center">✕</td>
    </tr>
    <tr>
      <td align="left"><strong>M4 · Auto</strong><br>Zevo sets up evaluation and runs the loop.</td>
      <td align="center">✓</td>
      <td align="center">✕</td>
      <td align="center">✓</td>
    </tr>
  </tbody>
</table>

### Levels of Training Autonomy

The table shows a common progression. Among training data, training method, and starting model, the user specifies all three at L1, any two at L2, any one at L3, and none at L4.

<table width="100%">
  <thead>
    <tr>
      <th width="480" align="left">Level</th>
      <th width="180" align="center">Execution</th>
      <th width="180" align="center">Training data</th>
      <th width="180" align="center">Training method</th>
      <th width="180" align="center">Starting model</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>L1 · Entry Autonomous</strong><br>Zevo tunes execution settings.</td>
      <td align="center">Zevo</td>
      <td align="center">User</td>
      <td align="center">User</td>
      <td align="center">User</td>
    </tr>
    <tr>
      <td align="left"><strong>L2 · Constraint Autonomous</strong><br>Zevo also selects the training data.</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
      <td align="center">User</td>
      <td align="center">User</td>
    </tr>
    <tr>
      <td align="left"><strong>L3 · Partially Autonomous</strong><br>Zevo also chooses the training method.</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
      <td align="center">User</td>
    </tr>
    <tr>
      <td align="left"><strong>L4 · Fully Autonomous</strong><br>Zevo also selects the starting model.</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
      <td align="center">Zevo</td>
    </tr>
  </tbody>
</table>

## Quick Start

> **Prerequisites:** Docker with the Compose plugin and Git. A host Python environment is not required.

Clone Zevo and create the five application containers:

```bash
git clone https://github.com/Zesearch/Zevo.git
cd Zevo
cp .env.example .env
docker compose up -d --build
docker compose ps
```

This starts PostgreSQL, the backend, the Web UI, the workflow scheduler, and the isolated held-out Test scheduler.

Install the optional host CLI and enter its interactive shell:

```bash
./install.sh
zevo
```

Open the Web UI at [http://localhost:5173](http://localhost:5173). The Web UI is the primary and recommended way to use Zevo. Compared with the CLI, it provides a more user-friendly interface for configuration, experiment creation, launching Runs, and monitoring progress.

Complete the initial configuration in the Web UI:

1. Open **Settings → Agent API** and save a credential for at least one Agent driver.
2. Recreate the Python services so they load the saved credential:

   ```bash
   docker compose up -d --force-recreate backend scheduler holdout-scheduler
   ```

3. Open **Agents** and choose a ready driver and model for each configurable LLM Agent.
4. Open **Settings → GPU Providers** and configure either a cloud GPU provider or a verified Instance/Cluster SSH connection.

The visible Web UI navigation contains:

- **Dashboard:** Launch a Run and view active Runs, saved models, time, cost, and improvement summaries.
- **Runs:** Monitor iterations, the Agent timeline, artifacts, Tickets, scores, and remote jobs.
- **Agents:** Configure driver and model choices and inspect instructions, Skills, Tickets, and heartbeats.
- **Tasks:** Define reusable objectives and Test contracts, then add reusable experiment Settings.
- **Files:** Upload and organize Test, Validation, and training files, or register remote datasets.
- **Models:** Inspect saved champion models, model cards, results, and lineage.
- **Settings:** Configure Agent credentials, cloud providers, SSH compute, Hugging Face, and Weights & Biases.

For a typical first Run, save the evaluation assets under **Files**, create a Task and optional Setting under **Tasks**, then choose **Launch run** on the Dashboard. Select the Workflow Control mode, configure the requested optimization and compute fields, review the summary, and launch.

For complete instructions, including file formats, every Task and Run parameter, Agent authentication, compute lifecycles, custom evaluators, monitoring, recovery, and CLI commands, see the [User Manual](https://zevoai.dev/docs).

## Citation

If you use Zevo in your research, please cite:

```bibtex
@misc{yang2026zeroevolvedautonomousmodel,
  title={From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo},
  author={Haoyan Yang and Sai Akhil Kogilathota and Xiang Li and Solha Park and Tianming Sha and Jiawei Zhou},
  year={2026},
  eprint={2612.22933},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.22933},
}
```

Zevo is released under the [Apache License 2.0](LICENSE).

## Team

Zevo is developed by the Zesearch NLP Lab at Stony Brook University:

- Haoyan Yang — [haoyan.yang@stonybrook.edu](mailto:haoyan.yang@stonybrook.edu)
- Sai Akhil Kogilathota — [saiakhilkogilathota@gmail.com](mailto:saiakhilkogilathota@gmail.com)
- Xiang Li — [xiang.li.13@stonybrook.edu](mailto:xiang.li.13@stonybrook.edu)
- Solha Park — [solha.park@stonybrook.edu](mailto:solha.park@stonybrook.edu)
- Tianming Sha — [tianming.sha@stonybrook.edu](mailto:tianming.sha@stonybrook.edu)
- Jiawei Zhou — [jiawei.zhou.1@stonybrook.edu](mailto:jiawei.zhou.1@stonybrook.edu)

We are interested in the self-improvement of LLMs and recursive self-improvement (RSI). If you have any questions or ideas, feel free to reach out.
