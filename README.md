# NeuralDB: Scaling Knowledge Editing in LLMs to 100,000 Facts with Neural KV Database

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.18028"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.18028-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.18028](https://arxiv.org/abs/2507.18028) |
|:---|:---|
| **Domain** | Knowledge editing for language models |
| **TL;DR** | NeuralDB stores edited facts as FFN-layer neural key-value entries and retrieves learned residuals only for matching edited facts. |

## Summary

NeuralDB is a scalable knowledge-editing method for language models. Instead of solving one large linear weight update, it stores edited facts as neural key-value entries in an FFN layer and retrieves a learned residual only when the current activation matches an edited fact.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +262.5 |
| `gpt-5.6-terra-xhigh` | +62.9 |
| `gpt-5.6-luna-xhigh` | +6.8 |
| `gpt-5.5-xhigh` | -65.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.18028 --mode innovate --agent claude-code
sw evaluate 2507.18028
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

