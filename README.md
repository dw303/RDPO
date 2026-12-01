# Diversify What You Observe, Not What You Generate: Rethinking Exploration in Agentic RLVR

Code for **RDPO (Retrieval Diversity Policy Optimization)**, submitted to NAACL 2027.

RL makes search agents more accurate on a single try, but their attempts start to look alike. Sample the same question many times and the attempts often run the same searches, read the same documents, and give the same wrong answer, so pass@k stops improving. RDPO rewards correct attempts that find answer-bearing documents the other attempts missed.

On Qwen2.5-7B, RDPO reaches the best average pass@32 over seven QA benchmarks: **+14.7 pp over GRPO** and **+3.9 pp over the strongest RL baseline**, with pass@1 on par with GRPO.

## Why documents, not text

Earlier work encourages exploration through what the model writes: token-level entropy ([DAPO](https://arxiv.org/abs/2503.14476)), textual diversity across responses to the same question ([DIVER](https://arxiv.org/abs/2509.26209)), bonuses for rarely seen final answers ([Outcome-based Exploration](https://arxiv.org/abs/2509.06941)), or a reward on whether any of k responses is correct ([Pass@k Training](https://arxiv.org/abs/2508.10751)). A search agent only gets new information from the documents it retrieves. Two attempts can be worded differently and still pull up the same document, and then they usually reach the same answer. So we measure diversity over retrieved documents instead.

Example: *In what year was the company that operates Rakuten Ichiba founded?*

**Different reasoning, same search, same document:**

```
<think> Ichiba is mostly used as a mobile app. </think>
<search> Rakuten Ichiba mobile company </search>
→ Doc #172: Rakuten Mobile, Inc. is a Japanese mobile network operator ...

<think> People shop on Ichiba with their phones. </think>
<search> Rakuten Ichiba mobile company </search>
→ Doc #172: Rakuten Mobile, Inc. is a Japanese mobile network operator ...
```

**Different searches, different documents:**

```
<think> I need the company that operates Rakuten Ichiba. </think>
<search> Operator of Rakuten Ichiba </search>
→ Doc #182: Rakuten Ichiba is a Japanese online marketplace operated by Rakuten Group, Inc.

<think> Let me check the history of Rakuten Ichiba. </think>
<search> History of Rakuten Ichiba </search>
→ Doc #55: Rakuten Ichiba was launched in 1997 by the company now known as Rakuten Group ...
```

## Reward

For each question, GRPO samples a group of attempts. Attempt *i* gets

$$R_i = R_{\text{acc}}(\tau_i) + \mathbb{1}[i \in \mathcal{E}] \cdot \frac{1}{N} \sum_{d \in D_i} \frac{1}{c(d)}$$

- $R_{\text{acc}}$: 1 if the answer is an exact match, 0 otherwise
- $\mathcal{E}$: correct attempts that stay within the search budget (1 search for NQ, 2 for HotpotQA)
- $D_i$: answer-bearing documents retrieved by attempt *i*, meaning documents that contain a gold answer
- $c(d)$: how many attempts in $\mathcal{E}$ retrieved document *d*
- $N$: how many distinct answer-bearing documents the attempts in $\mathcal{E}$ retrieved

A document that many attempts found is worth little to each of them. A document only one attempt found is worth a lot.

## Results

Each cell is pass@1&nbsp;/&nbsp;pass@32. pass@k is the chance that at least one of k attempts is correct.

**Qwen2.5-7B**

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---|---|---|---|---|---|---|---|---|
| Base&nbsp;Model | 0.214&nbsp;/&nbsp;0.718 | 0.338&nbsp;/&nbsp;0.797 | 0.196&nbsp;/&nbsp;0.733 | 0.172&nbsp;/&nbsp;0.649 | 0.158&nbsp;/&nbsp;0.671 | 0.064&nbsp;/&nbsp;0.452 | 0.192&nbsp;/&nbsp;0.680 | 0.191&nbsp;/&nbsp;0.671 |
| PPO | 0.388&nbsp;/&nbsp;0.561 | **0.566**&nbsp;/&nbsp;0.695 | 0.381&nbsp;/&nbsp;0.618 | 0.319&nbsp;/&nbsp;0.509 | 0.303&nbsp;/&nbsp;0.487 | 0.118&nbsp;/&nbsp;0.298 | 0.336&nbsp;/&nbsp;0.544 | 0.344&nbsp;/&nbsp;0.530 |
| GRPO | **0.395**&nbsp;/&nbsp;0.572 | 0.560&nbsp;/&nbsp;0.704 | **0.388**&nbsp;/&nbsp;0.631 | 0.326&nbsp;/&nbsp;0.521 | 0.297&nbsp;/&nbsp;0.498 | 0.125&nbsp;/&nbsp;0.312 | 0.360&nbsp;/&nbsp;0.560 | 0.350&nbsp;/&nbsp;0.543 |
| Clip-Higher | 0.381&nbsp;/&nbsp;0.588 | 0.549&nbsp;/&nbsp;0.716 | 0.374&nbsp;/&nbsp;0.642 | 0.312&nbsp;/&nbsp;0.533 | 0.286&nbsp;/&nbsp;0.509 | 0.108&nbsp;/&nbsp;0.322 | 0.344&nbsp;/&nbsp;0.576 | 0.336&nbsp;/&nbsp;0.555 |
| DIVER-TD | 0.362&nbsp;/&nbsp;0.619 | 0.527&nbsp;/&nbsp;0.738 | 0.351&nbsp;/&nbsp;0.667 | 0.298&nbsp;/&nbsp;0.566 | 0.292&nbsp;/&nbsp;0.548 | 0.111&nbsp;/&nbsp;0.359 | 0.328&nbsp;/&nbsp;0.608 | 0.324&nbsp;/&nbsp;0.586 |
| Batch&nbsp;Exploration | 0.247&nbsp;/&nbsp;0.601 | 0.396&nbsp;/&nbsp;0.722 | 0.263&nbsp;/&nbsp;0.679 | 0.201&nbsp;/&nbsp;0.512 | 0.212&nbsp;/&nbsp;0.503 | 0.058&nbsp;/&nbsp;0.241 | 0.224&nbsp;/&nbsp;0.496 | 0.229&nbsp;/&nbsp;0.536 |
| Pass@k&nbsp;Training | 0.376&nbsp;/&nbsp;0.681 | 0.541&nbsp;/&nbsp;0.776 | 0.379&nbsp;/&nbsp;0.721 | 0.329&nbsp;/&nbsp;0.636 | 0.306&nbsp;/&nbsp;0.657 | 0.133&nbsp;/&nbsp;0.428 | 0.352&nbsp;/&nbsp;0.656 | 0.345&nbsp;/&nbsp;0.651 |
| **RDPO** | 0.389&nbsp;/&nbsp;**0.735** | 0.553&nbsp;/&nbsp;**0.812** | 0.372&nbsp;/&nbsp;**0.754** | **0.334**&nbsp;/&nbsp;**0.668** | **0.311**&nbsp;/&nbsp;**0.692** | **0.146**&nbsp;/&nbsp;**0.471** | **0.368**&nbsp;/&nbsp;**0.696** | **0.353**&nbsp;/&nbsp;**0.690** |

**Llama-3.1-8B**

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---|---|---|---|---|---|---|---|---|
| Base&nbsp;Model | 0.231&nbsp;/&nbsp;0.726 | 0.371&nbsp;/&nbsp;**0.818** | 0.184&nbsp;/&nbsp;0.719 | 0.181&nbsp;/&nbsp;0.662 | 0.149&nbsp;/&nbsp;0.664 | 0.071&nbsp;/&nbsp;0.468 | 0.208&nbsp;/&nbsp;0.704 | 0.199&nbsp;/&nbsp;0.680 |
| PPO | 0.402&nbsp;/&nbsp;0.578 | **0.583**&nbsp;/&nbsp;0.712 | 0.376&nbsp;/&nbsp;0.627 | 0.331&nbsp;/&nbsp;0.524 | 0.296&nbsp;/&nbsp;0.511 | 0.127&nbsp;/&nbsp;0.317 | 0.344&nbsp;/&nbsp;0.568 | 0.351&nbsp;/&nbsp;0.548 |
| GRPO | 0.397&nbsp;/&nbsp;0.583 | 0.571&nbsp;/&nbsp;0.709 | **0.392**&nbsp;/&nbsp;0.641 | 0.322&nbsp;/&nbsp;0.518 | 0.311&nbsp;/&nbsp;0.506 | 0.121&nbsp;/&nbsp;0.325 | 0.352&nbsp;/&nbsp;0.552 | 0.352&nbsp;/&nbsp;0.548 |
| Clip-Higher | **0.405**&nbsp;/&nbsp;0.611 | 0.562&nbsp;/&nbsp;0.731 | 0.369&nbsp;/&nbsp;0.648 | 0.318&nbsp;/&nbsp;0.547 | 0.302&nbsp;/&nbsp;0.526 | 0.119&nbsp;/&nbsp;0.338 | 0.328&nbsp;/&nbsp;0.584 | 0.343&nbsp;/&nbsp;0.569 |
| DIVER-TD | 0.371&nbsp;/&nbsp;0.637 | 0.544&nbsp;/&nbsp;0.749 | 0.358&nbsp;/&nbsp;0.676 | 0.309&nbsp;/&nbsp;0.571 | 0.288&nbsp;/&nbsp;0.569 | 0.116&nbsp;/&nbsp;0.351 | 0.336&nbsp;/&nbsp;0.600 | 0.332&nbsp;/&nbsp;0.593 |
| Batch&nbsp;Exploration | 0.268&nbsp;/&nbsp;0.629 | 0.421&nbsp;/&nbsp;0.741 | 0.252&nbsp;/&nbsp;0.694 | 0.214&nbsp;/&nbsp;0.531 | 0.227&nbsp;/&nbsp;0.522 | 0.069&nbsp;/&nbsp;0.262 | 0.240&nbsp;/&nbsp;0.528 | 0.242&nbsp;/&nbsp;0.558 |
| Pass@k&nbsp;Training | 0.384&nbsp;/&nbsp;0.704 | 0.556&nbsp;/&nbsp;0.794 | 0.385&nbsp;/&nbsp;0.712 | 0.336&nbsp;/&nbsp;0.651 | **0.318**&nbsp;/&nbsp;0.677 | 0.138&nbsp;/&nbsp;0.441 | 0.360&nbsp;/&nbsp;0.680 | 0.354&nbsp;/&nbsp;0.666 |
| **RDPO** | 0.396&nbsp;/&nbsp;**0.741** | 0.574&nbsp;/&nbsp;0.809 | 0.381&nbsp;/&nbsp;**0.758** | **0.341**&nbsp;/&nbsp;**0.683** | 0.314&nbsp;/&nbsp;**0.689** | **0.152**&nbsp;/&nbsp;**0.486** | **0.376**&nbsp;/&nbsp;**0.712** | **0.362**&nbsp;/&nbsp;**0.697** |

## Setup

Training is built on [Search-R1](https://github.com/PeterGriffinJin/Search-R1) (verl + vLLM).

```bash
conda create -n rdpo python=3.9 && conda activate rdpo
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3
pip install -e .
pip install flash-attn --no-build-isolation
pip install wandb
```

The retriever needs its own environment:

```bash
conda create -n retriever python=3.10 && conda activate retriever
conda install pytorch==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install -c pytorch -c nvidia faiss-gpu=1.8.0
pip install transformers datasets pyserini uvicorn fastapi
```

**Corpus and index.** E5 index over the 2018 Wikipedia dump:

```bash
python scripts/download.py --save_path $CORPUS_DIR
cat $CORPUS_DIR/part_* > $CORPUS_DIR/e5_Flat.index
gzip -d $CORPUS_DIR/wiki-18.jsonl.gz
```

**Training data.** NQ + HotpotQA train:

```bash
python scripts/data_process/qa_search_train_merge.py --local_dir data/nq_hotpotqa_train --data_sources nq,hotpotqa
python scripts/data_process/qa_search_test_merge.py  --local_dir data/nq_hotpotqa_train --data_sources nq,hotpotqa
```

## Training

Start the retriever, then train:

```bash
conda activate retriever && CORPUS_DIR=$CORPUS_DIR bash retrieval_launch.sh
conda activate rdpo && bash train_rdpo.sh
```

The default is Qwen2.5-7B on 4 GPUs. For Llama-3.1-8B, run `BASE_MODEL=meta-llama/Llama-3.1-8B bash train_rdpo.sh`. Each question gets 5 attempts, with up to 4 searches each. The search budgets are set in `verl/trainer/config/ppo_trainer.yaml` under `rdpo.budget`.

## Code

The only changes to Search-R1 are the reward and the files that load it:

```
rdpo/
  answer.py           exact match and the answer-bearing document check
  reward.py           the RDPO reward
  reward_manager.py   connects the reward to verl (groups attempts by question)
verl/trainer/main_ppo.py   uses the RDPO reward manager instead of Search-R1's EM-only one
train_rdpo.sh
```

## Acknowledgements

This code builds on [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and [verl](https://github.com/volcengine/verl).
