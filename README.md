# ToolPRMBench: Evaluating and Advancing Process Reward Models for Tool-using Agents

[![Paper](https://img.shields.io/badge/Paper-arXiv:2508.01191-%23f2806bff.svg)](https://arxiv.org/abs/2601.12294) [![Code](https://img.shields.io/badge/Code-GitHub-%238a91faff.svg)]() [![Daily](https://img.shields.io/badge/Daily_Paper-Hugging_Face-%2340D9B0.svg)](https://huggingface.co/papers/2601.12294)

This repository contains the official Python implementation of the framework described in the paper **"ToolPRMBench: Evaluating and Advancing Process Reward Models for Tool-using Agents."**

## News

- **[01/20/2026]** Our paper is available on [arXiv](https://arxiv.org/abs/2601.12294).
- **[01/17/2026]** GitHub repository created. Code release is coming soon.

## Introduction

Reward-guided search methods have demon- strated strong potential in enhancing tool-using agents by effectively guiding sampling and ex- ploration over complex action spaces. As a core design, those search methods utilize process reward models (PRMs) to provide step-level rewards, enabling more fine-grained monitor- ing. However, there is a lack of systematic and reliable evaluation benchmarks for PRMs in tool-using settings. In this paper, we intro- duce **ToolPRMBench**s, a large-scale benchmark specifically designed to evaluate PRMs for tool- using agents. ToolPRMBench is built on top of several representative tool-using benchmarks and converts agent trajectories into step-level test cases. Each case contains the interac- tion history, a correct action, a plausible but incorrect alternative, and relevant tool meta- data. We respectively utilize offline sampling to isolate local single-step errors and online sampling to capture realistic multi-step failures from full agent rollouts. A multi-LLM verifica- tion pipeline is proposed to reduce label noise and ensure data quality. We conduct exten- sive experiments across large language models, general PRMs, and tool-specialized PRMs on ToolPRMBench. The results reveal clear differ- ences in PRM effectiveness and highlight the potential of specialized PRMs for tool-using.

<p align="center">
  <img src="figure/illustration.png" alt="illustration" width="50%" /><br>
  <em>Figure 1:</em> Comparison between ToolPRMBench and other RewardBench.
</p>


## Contribution

⭐ **New Benchmark.** We propose ToolPRMBench, a large-scale benchmark carefully constructed for systematic evaluation of PRMs  in tool-using settings.

⭐ **Comprehensive Evaluation.** We benchmark a series of LLMs, gen- eral PRMs, and tool-using specialized PRMs in ToolPRMBench, building a comprehensive PRMs leaderboard in the tool-using scenario.

⭐ **Further Insights.** We conduct further analysis, including meta-evaluation and cost analysis, providing findings and insights for future reward-guided trajectory searching in tool-using.


<p align="center">
  <img src="figure/main.png" alt="main" width="100%" /><br>
  <em>Figure 2:</em> The overview pipeline of ToolPRMBench, including trajectory sampling, data verification & filtering, and
ToolPRM training.
</p>

## Citation

If our repo helped you out, we'd love it if you gave us a citation! Thanks for supporting our work!

```tex
@article{li2026toolprmbench,
      title={ToolPRMBench: Evaluating and Advancing Process Reward Models for Tool-using Agents}, 
      author={Dawei Li and Yuguang Yao and Zhen Tan and Huan Liu and Ruocheng Guo},
      year={2026},
      eprint={2601.12294},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.12294}, 
}
```