# Diversify What You Observe, Not What You Generate: Rethinking Exploration in Agentic RLVR

Code for **RDPO (Retrieval Diversity Policy Optimization)**, submitted to NAACL 2027.

RL makes search agents more accurate on a single try, but their attempts start to look alike. Sample the same question many times and the attempts often run the same searches, read the same documents, and give the same wrong answer, so pass@k stops improving. RDPO rewards correct attempts that find answer-bearing documents the other attempts missed.

On Qwen2.5-7B, RDPO reaches the best average pass@32 over seven QA benchmarks: **+14.7 pp over GRPO** and **+3.9 pp over the strongest RL baseline**, with pass@1 on par with GRPO.

## Why documents, not text

Earlier work encourages exploration through what the model writes: token-level entropy ([DAPO](https://arxiv.org/abs/2503.14476)), textual diversity across responses to the same question ([DIVER](https://arxiv.org/abs/2509.26209)), bonuses for rarely seen final answers ([Outcome-based Exploration](https://arxiv.org/abs/2509.06941)), or a reward on whether any of k responses is correct ([Pass@k Training](https://arxiv.org/abs/2508.10751)). A search agent only gets new information from the documents it retrieves. Two attempts can be worded differently and still pull up the same document, and then they usually reach the same answer. So we measure diversity over retrieved documents instead.

Here is an example question: *In what year was the company that operates Rakuten Ichiba founded?*

**Different reasoning, same document.** The two attempts reason differently, but issue the same first search and get the same document.

```
<think> Ichiba is mostly used as a mobile app. </think>
<search> Rakuten Ichiba mobile company </search>
→ Doc #172: Rakuten Mobile, Inc. is a Japanese mobile network operator ...

<think> People shop on Ichiba with their phones. </think>
<search> Rakuten Ichiba mobile company </search>
→ Doc #172: Rakuten Mobile, Inc. is a Japanese mobile network operator ...
```

**Different documents.** The two attempts search for different things from the first step, so they get different documents.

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

A document that many attempts found is worth little to each of them. A document only one attempt found is worth a lot. Only correct attempts get the bonus, and attempts that go over the search budget get none.

The bonus is also each attempt's Shapley value in a game where a set of attempts scores the number of answer-bearing documents they retrieve together. Dividing by $N$ makes the bonuses in a group add up to 1.

## Results

Qwen2.5-7B. pass@k is the chance that at least one of k attempts is correct.

**pass@1**

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---|---|---|---|---|---|---|---|---|
| Base Model | 0.214 | 0.338 | 0.196 | 0.172 | 0.158 | 0.064 | 0.192 | 0.191 |
| PPO | 0.388 | **0.566** | 0.381 | 0.319 | 0.303 | 0.118 | 0.336 | 0.344 |
| GRPO | **0.395** | 0.560 | **0.388** | 0.326 | 0.297 | 0.125 | 0.360 | 0.350 |
| Clip-Higher | 0.381 | 0.549 | 0.374 | 0.312 | 0.286 | 0.108 | 0.344 | 0.336 |
| DIVER-TD | 0.362 | 0.527 | 0.351 | 0.298 | 0.292 | 0.111 | 0.328 | 0.324 |
| Batch Exploration | 0.247 | 0.396 | 0.263 | 0.201 | 0.212 | 0.058 | 0.224 | 0.229 |
| Pass@k Training | 0.376 | 0.541 | 0.379 | 0.329 | 0.306 | 0.133 | 0.352 | 0.345 |
| **RDPO** | 0.389 | 0.553 | 0.372 | **0.334** | **0.311** | **0.146** | **0.368** | **0.353** |

**pass@32**

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---|---|---|---|---|---|---|---|---|
| Base Model | 0.718 | 0.797 | 0.733 | 0.649 | 0.671 | 0.452 | 0.680 | 0.671 |
| PPO | 0.561 | 0.695 | 0.618 | 0.509 | 0.487 | 0.298 | 0.544 | 0.530 |
| GRPO | 0.572 | 0.704 | 0.631 | 0.521 | 0.498 | 0.312 | 0.560 | 0.543 |
| Clip-Higher | 0.588 | 0.716 | 0.642 | 0.533 | 0.509 | 0.322 | 0.576 | 0.555 |
| DIVER-TD | 0.619 | 0.738 | 0.667 | 0.566 | 0.548 | 0.359 | 0.608 | 0.586 |
| Batch Exploration | 0.601 | 0.722 | 0.679 | 0.512 | 0.503 | 0.241 | 0.496 | 0.536 |
| Pass@k Training | 0.681 | 0.776 | 0.721 | 0.636 | 0.657 | 0.428 | 0.656 | 0.651 |
| **RDPO** | **0.735** | **0.812** | **0.754** | **0.668** | **0.692** | **0.471** | **0.696** | **0.690** |

On average, every other RL method ends up below the base model at pass@32. RDPO is the only one above it.

**Picking one answer.** In practice you usually need a single answer, so we also check whether the right attempt can be picked. We sample 64 attempts and choose one by majority vote or with an LLM judge. GPT-6-Luna sees all attempts at once and names the correct one. Qwen2.5-72B-Instruct rates each attempt separately, and we keep the one with the highest P(yes).

| Method | pass@1 | maj@64 | Best-of-64 (GPT-6-Luna) | Best-of-64 (Qwen2.5-72B-Instruct) |
|---|---|---|---|---|
| GRPO | 0.350 | 0.384 | 0.412 | 0.398 |
| Pass@k Training | 0.345 | 0.402 | 0.451 | 0.431 |
| **RDPO** | **0.353** | **0.427** | **0.487** | **0.463** |

**Where the gain comes from.** We split pass@k into two parts. reach@k asks whether any of the k attempts retrieved an answer-bearing document. conv@k asks whether the agent answers correctly once one is retrieved. At k = 32, reach@k goes from 71.2% with GRPO to 91.2% with RDPO, while conv@k barely moves (74.5% vs. 75.3%). RDPO finds the right documents more often. It does not read them any better.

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
