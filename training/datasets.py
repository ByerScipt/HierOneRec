# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import ast
import json
import os
import random
from typing import List

import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm

from training.model import interleave_gap_feedback_tokens, interleave_gap_tokens


def read_interaction_table(path):
    if isinstance(path, pd.DataFrame):
        return path.copy()
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported interaction table format: {path}")


class Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id: int = self.tokenizer.bos_token_id
        self.eos_id: int = self.tokenizer.eos_token_id

    def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
        assert type(s) is str
        t = self.tokenizer.encode(s)
        while t and t[0] == self.bos_id:
            t = t[1:]
        while t and t[-1] == self.eos_id:
            t = t[:-1]
        if bos and self.bos_id is not None:
            t = [self.bos_id] + t
        if eos and self.eos_id is not None:
            t = t + [self.eos_id]
        return t

    def decode(self, t: List[int]) -> str:
        return self.tokenizer.decode(t)


class BaseDataset(Dataset):
    def __init__(
        self,
        tokenizer=None,
        max_len=2048,
        test=False,
        category="",
        dedup=False,
        seed=None,
    ):
        super().__init__()
        self.data = None
        self.inputs = None
        self.tokenizer = None
        if tokenizer is not None:
            self.tokenizer = Tokenizer(tokenizer)
        if seed is not None:
            random.seed(seed)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup

    def __len__(self):
        return len(self.data)

    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
        self.inputs = inputs

    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp

    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

    def pre(self, idx):
        raise NotImplementedError(None)

    def get_history(self, row):
        raise NotImplementedError

    def generate_prompt(self, data_point):
        return f"### User Input: \n{data_point['input']}\n\n### Response:\n{data_point['output']}"


class CSVBaseDataset(BaseDataset):
    def __init__(
        self,
        train_file,
        sample=-1,
        seed=0,
        max_len=2048,
        category="",
        dedup=False,
        tokenizer=None,
        test=False,
    ):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        self.data = read_interaction_table(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)


class JSONBaseDataset(BaseDataset):
    def __init__(
        self,
        item_file=None,
        index_file=None,
        tokenizer=None,
        max_len=2048,
        test=False,
        category="",
        dedup=False,
        seed=None,
    ):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        with open(item_file, "r") as f:
            self.item_feat = json.load(f)
        with open(index_file, "r") as f:
            self.indices = json.load(f)


class SidSFTDataset(CSVBaseDataset):
    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        K=4,
        dedup=False,
    ):
        super().__init__(
            train_file, sample, seed, max_len, category, dedup, tokenizer, test
        )
        self.get_inputs()

    def get_history(self, row):
        row["history_item_sid"] = ast.literal_eval(row["history_item_sid"])
        L = len(row["history_item_sid"])
        history = ""
        history_str = ", ".join(row["history_item_sid"])
        for i in range(L):
            if i == 0:
                history += row["history_item_sid"][i]
            else:
                history += ", " + row["history_item_sid"][i]
        target_item = str(row["item_sid"])
        target_item_sid = row["item_sid"]
        last_history_item_sid = (
            row["history_item_sid"][-1] if row["history_item_sid"] else None
        )
        return {
            "input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
            "output": target_item + "\n",
            "history_str": history_str,
            "dedup": target_item_sid == last_history_item_sid,
        }

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history["output"]
        history["output"] = ""
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        attention_mask = [1] * len(tokens)
        if self.test:
            return {"input_ids": tokens, "attention_mask": attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {
            "input_ids": tokens[-self.max_len :],
            "attention_mask": attention_mask[-self.max_len :],
            "labels": labels[-self.max_len :],
        }


class EvalSidDataset(CSVBaseDataset):
    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        K=4,
        dedup=False,
    ):
        super().__init__(
            train_file, sample, seed, max_len, category, dedup, tokenizer, test
        )
        self.get_inputs()

    def generate_example_prompt(self, data_point):
        return f"### Example {data_point['idx']}:\n{data_point['input']} \n\n### Response:\n{data_point['output']}\n"

    def get_history(self, row):
        row["history_item_sid"] = ast.literal_eval(row["history_item_sid"])
        L = len(row["history_item_sid"])
        history = ""
        for i in range(L):
            if i == 0:
                history += row["history_item_sid"][i]
            else:
                history += ", " + row["history_item_sid"][i]
        target_item = str(row["item_sid"])
        target_item_sid = row["item_sid"]
        last_history_item_sid = (
            row["history_item_sid"][-1] if row["history_item_sid"] else None
        )
        return {
            "input": f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}",
            "output": target_item + "\n",
            "dedup": target_item_sid == last_history_item_sid,
        }

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history["output"]
        history["output"] = ""
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        attention_mask = [1] * len(tokens)
        if self.test:
            return {"input_ids": tokens, "attention_mask": attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {
            "input_ids": tokens[-self.max_len :],
            "attention_mask": attention_mask[-self.max_len :],
            "labels": labels[-self.max_len :],
        }


class SidItemFeatDataset(JSONBaseDataset):
    def __init__(
        self,
        item_file,
        index_file,
        tokenizer=None,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
    ):
        super().__init__(
            item_file=item_file,
            index_file=index_file,
            tokenizer=tokenizer,
            max_len=max_len,
            test=test,
            category=category,
            dedup=False,
            seed=seed,
        )
        self.sid2title = {}
        self.title2sid = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]["title"]
                alignment_text = self.item_feat[item_id].get("alignment_text", title)
                if len(sids) >= 3:
                    combined_sid = "".join(sids)
                    self.sid2title[combined_sid] = title
                    self.title2sid[alignment_text] = combined_sid
        self.data = []
        for sid, title in self.sid2title.items():
            self.data.append({"task": "sid2title", "input": sid, "output": title})
        for title, sid in self.title2sid.items():
            self.data.append({"task": "title2sid", "input": title, "output": sid})
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        if self.tokenizer is not None:
            self.get_inputs()

    def generate_prompt(self, data_point):
        if data_point["task"] == "title2sid":
            prompt = f"Which item has the title: {data_point['input']}?"
            data_point["output"]
        else:
            prompt = f'''What is the title of item "{data_point["input"]}"?'''
            data_point["output"]
        return f"### User Input: \n{prompt}\n\n### Response:\n"

    def pre(self, idx):
        if self.tokenizer is None:
            return self.data[idx]
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nAnswer the question about item identification.\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        data_point = self.data[idx]
        prompt = self.generate_prompt(data_point)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {"input_ids": tokens, "attention_mask": attention_mask}
        target = data_point["output"] + "\n"
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        response_budget = max(1, self.max_len - len(tokens))
        if len(golden_tokens) > response_budget:
            golden_tokens = golden_tokens[:response_budget]
            if self.tokenizer.eos_id is not None:
                golden_tokens[-1] = self.tokenizer.eos_id
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        return {
            "input_ids": tokens[-self.max_len :],
            "attention_mask": attention_mask[-self.max_len :],
            "labels": labels[-self.max_len :],
        }


class FusionSeqRecDataset(BaseDataset):
    def __init__(
        self,
        train_file,
        item_file,
        index_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        dedup=False,
    ):
        BaseDataset.__init__(self, tokenizer, max_len, test, category, dedup, seed)
        self.data = read_interaction_table(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        with open(item_file, "r") as f:
            self.item_feat = json.load(f)
        with open(index_file, "r") as f:
            self.indices = json.load(f)
        self.sid2title = {}
        self.sid2description = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]["title"]
                description = self.item_feat[item_id]["description"]
                processed_description = self._process_description(description, title)
                if len(sids) >= 3:
                    combined_sid = "".join(sids)
                    self.sid2title[combined_sid] = title
                    self.sid2description[combined_sid] = processed_description
        self.get_inputs()

    def _process_description(self, description, title):
        if not description or description == "":
            return title
        if isinstance(description, list):
            desc_list = description
        elif (
            isinstance(description, str)
            and description.startswith("[")
            and description.endswith("]")
        ):
            try:
                desc_list = ast.literal_eval(description)
            except:
                return description if description.strip() else title
        else:
            return description if description.strip() else title
        if desc_list:
            non_empty_descriptions = [
                desc for desc in desc_list if desc and desc.strip()
            ]
            if non_empty_descriptions:
                longest_desc = max(non_empty_descriptions, key=len)
                return longest_desc
            else:
                return title
        else:
            return title

    def generate_prompt_title(self, history):
        return f"The user has sequentially interacted with items {history}. Can you recommend the next item for him? Tell me the title of the item"

    def generate_prompt_description(self, history):
        return f"Please review the user's historical interactions: {history}, and describe what kind of item he still needs."

    def get_history(self, row):
        history_item_sid = ast.literal_eval(row["history_item_sid"])
        history_str = ", ".join(history_item_sid)
        target_sid = row["item_sid"]
        if target_sid in self.sid2title:
            target_title = self.sid2title[target_sid]
        else:
            target_title = target_sid
        if target_sid in self.sid2description:
            target_description = self.sid2description[target_sid]
            if (
                isinstance(target_description, str)
                and target_description.startswith("['")
                and target_description.endswith("']")
            ):
                try:
                    desc_list = ast.literal_eval(target_description)
                    target_description = (
                        desc_list[0] if desc_list else target_description
                    )
                except:
                    pass
        else:
            target_description = f"An item with semantic ID {target_sid}"
        last_history_sid = history_item_sid[-1] if history_item_sid else None
        is_duplicate = target_sid == last_history_sid
        return {
            "history_str": history_str,
            "target_title": target_title,
            "target_description": target_description,
            "target_sid": target_sid,
            "dedup": is_duplicate,
        }

    def generate_formatted_prompt(self, prompt, response):
        return f"### User Input: \n{prompt}\n\n### Response:\n"

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you recommend the next item for the user based on their interaction history?\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history_data = self.get_history(self.data.iloc[idx])
        if self.dedup and history_data["dedup"]:
            return None
        prompt = self.generate_prompt_title(history_data["history_str"])
        target = history_data["target_title"] + "\n"
        formatted_prompt = self.generate_formatted_prompt(prompt, "")
        tokens = tokens + self.tokenizer.encode(formatted_prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {"input_ids": tokens, "attention_mask": attention_mask}
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        return {
            "input_ids": tokens[-self.max_len :],
            "attention_mask": attention_mask[-self.max_len :],
            "labels": labels[-self.max_len :],
        }


class GapEvalSidDataset(EvalSidDataset):
    def __init__(
        self,
        *args,
        gap_token_ids,
        gap_history_lengths,
        gap_tokens,
        gap_offset,
        gap_source_index_column,
        **kwargs,
    ):
        self.gap_token_ids = gap_token_ids
        self.gap_history_lengths = gap_history_lengths
        self.gap_tokens = gap_tokens
        self.gap_offset = int(gap_offset)
        self.gap_source_index_column = str(gap_source_index_column)
        super().__init__(*args, **kwargs)

    def get_history(self, row):
        if self.gap_source_index_column not in row:
            raise KeyError(
                f"evaluation row lacks {self.gap_source_index_column!r} for gap lookup"
            )
        source_index = int(row[self.gap_source_index_column])
        (history, sids) = interleave_gap_tokens(
            row["history_item_sid"],
            self.gap_offset + source_index,
            self.gap_token_ids,
            self.gap_history_lengths,
            self.gap_tokens,
        )
        target_sid = str(row["item_sid"])
        return {
            "input": f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}",
            "output": target_sid + "\n",
            "dedup": target_sid == (sids[-1] if sids else None),
        }


class GapFeedbackEvalSidDataset(GapEvalSidDataset):
    def __init__(
        self,
        *args,
        feedback_token_ids,
        skip_token_ids,
        feedback_history_lengths,
        feedback_tokens,
        skip_tokens,
        feedback_offset,
        **kwargs,
    ):
        self.feedback_token_ids = feedback_token_ids
        self.skip_token_ids = skip_token_ids
        self.feedback_history_lengths = feedback_history_lengths
        self.feedback_tokens = feedback_tokens
        self.skip_tokens = skip_tokens
        self.feedback_offset = int(feedback_offset)
        super().__init__(*args, **kwargs)

    def get_history(self, row):
        if self.gap_source_index_column not in row:
            raise KeyError(
                f"evaluation row lacks {self.gap_source_index_column!r} for context lookup"
            )
        source_index = int(row[self.gap_source_index_column])
        (history, sids) = interleave_gap_feedback_tokens(
            row["history_item_sid"],
            self.gap_offset + source_index,
            self.feedback_offset + source_index,
            self.gap_token_ids,
            self.gap_history_lengths,
            self.gap_tokens,
            self.feedback_token_ids,
            self.skip_token_ids,
            self.feedback_history_lengths,
            self.feedback_tokens,
            self.skip_tokens,
        )
        target_sid = str(row["item_sid"])
        return {
            "input": f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}",
            "output": target_sid + "\n",
            "dedup": target_sid == (sids[-1] if sids else None),
        }
