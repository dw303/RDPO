"""verl reward manager for RDPO (replaces Search-R1's EM-only RewardManager).

Attempts for the same question share a `uid` (GRPO group). Search results are found with
`info_mask` (0 on tokens inserted by the environment), so text the model writes itself
can never be mistaken for a retrieved document.
"""
from collections import defaultdict

import torch

from .reward import diversity_bonus, score_response


class RDPORewardManager:
    def __init__(self, tokenizer, num_examine=0, diversity=True, budget=None):
        self.tokenizer = tokenizer
        self.num_examine = num_examine      # decoded examples to print per data source
        self.diversity = diversity          # False: plain EM reward (GRPO, validation)
        self.budget = dict(budget or {})    # data_source -> max search calls to join E

    def _split(self, ids, mask):
        """Split a response into the text the model wrote and the inserted search results."""
        policy, infos, run, run_mask = [], [], [], None
        for t, m in zip(ids, mask):
            if run and m != run_mask:
                (policy if run_mask else infos).append(self.tokenizer.decode(run))
                run = []
            run_mask = m
            run.append(t)
        if run:
            (policy if run_mask else infos).append(self.tokenizer.decode(run))
        return "".join(policy), infos

    def __call__(self, data):
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        prompt_len = data.batch["prompts"].shape[-1]
        has_mask = "info_mask" in data.batch.keys()
        printed = defaultdict(int)

        items = []
        for i in range(len(data)):
            item = data[i]
            resp_len = int(item.batch["attention_mask"][prompt_len:].sum())
            ids = item.batch["responses"][:resp_len].tolist()
            mask = item.batch["info_mask"][prompt_len:][:resp_len].tolist() if has_mask else [1] * resp_len
            policy_text, info_texts = self._split(ids, mask)

            golds = list(item.non_tensor_batch["reward_model"]["ground_truth"]["target"])
            source = item.non_tensor_batch["data_source"]
            r = score_response(policy_text, info_texts, golds)
            r.update(source=source, resp_len=resp_len)
            items.append(r)

            if printed[source] < self.num_examine:
                printed[source] += 1
                print(self.tokenizer.decode(ids))

        bonus = [0.0] * len(items)
        uids = data.non_tensor_batch.get("uid") if self.diversity else None
        if uids is not None:
            groups = defaultdict(list)
            for i, u in enumerate(uids):
                groups[u].append(i)
            for idx in groups.values():
                in_e = [items[i]["correct"] and items[i]["n_search"] <= self._budget(items[i]["source"]) for i in idx]
                for i, b in zip(idx, diversity_bonus(in_e, [items[i]["gold_docs"] for i in idx])):
                    bonus[i] = b

        for i, r in enumerate(items):
            reward[i, r["resp_len"] - 1] = float(r["correct"]) + bonus[i]
        return reward

    def _budget(self, source):
        if source not in self.budget:
            raise ValueError(f"No search budget for data source '{source}'. Set rdpo.budget.{source}.")
        return self.budget[source]
