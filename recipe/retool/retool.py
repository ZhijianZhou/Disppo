# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DisPPO ReTool recipe.

This module provides the dataset class, custom sandbox-fusion tool, and reward
functions used by the multi-turn tool-augmented reasoning experiments
(``Section: Multi-turn Tool-Augmented Reasoning`` in the DisPPO paper).
The tool itself wraps Python execution through SandboxFusion; the reward
combines a strict-boxed correctness signal from ``math_dapo`` with a small
shaping bonus on the number of tool turns.
"""
import logging
import re
from typing import Any

import datasets

from verl.tools.base_tool import OpenAIFunctionToolSchema
from verl.tools.sandbox_fusion_tools import SandboxFusionTool
from verl.utils.dataset import RLHFDataset
from verl.utils.reward_score import math_dapo
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sandbox boilerplate prepended to every code snippet executed in the sandbox.
#
# Many AIME / DAPO-Math problems rely on standard library modules that the
# fresh sandbox interpreter does not import by default (e.g. ``math``,
# ``itertools``). We inject the imports here so that the model can write
# concise snippets like ``print(gcd(60, 84))`` without explicit imports.
# ---------------------------------------------------------------------------
WRAPPER_CODE = """
import traceback
from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
try:
    import numpy as np
except ImportError:
    pass
try:
    import sympy
except ImportError:
    pass

"""


class CustomSandboxFusionTool(SandboxFusionTool):
    """Sandbox tool with markdown code-block stripping and stdlib import injection.

    Differences from the base ``SandboxFusionTool``:
      - Accepts both ```` ```python ```` and ```` ```py ```` fences.
      - Prepends ``WRAPPER_CODE`` so common stdlib modules are importable.
      - Preserves the ``(msg, turn_reward, metadata)`` 3-tuple contract.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)
        self.code_pattern2 = re.compile(r"```py(.*?)```", re.DOTALL)

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[str, float, dict]:
        code = parameters.get("code", "")
        matches = self.code_pattern.findall(code)
        if matches:
            code = matches[0].strip()
        matches2 = self.code_pattern2.findall(code)
        if matches2:
            code = matches2[0].strip()

        code = WRAPPER_CODE + code
        timeout = parameters.get("timeout", self.default_timeout)
        language = parameters.get("language", self.default_language)
        if not isinstance(code, str):
            code = str(code)

        result = await self.execution_pool.execute.remote(
            self.execute_code, instance_id, code, timeout, language
        )
        # Base SandboxFusionTool.execute_code returns a plain string. Keep the
        # 3-tuple shape so we stay compatible with the agent loop; turn-level
        # reward shaping is handled inside the reward function instead.
        return result, None, None


# Suffix appended to every prompt to enforce a parseable answer format.
answer_format = """\nThe answer format must be: \\boxed{'The final answer goes here.'}"""


class CustomRLHFDataset(RLHFDataset):
    """Dataset wrapper for AIME-2024 / AIME-2025 / BeyondAIME / DAPO-Math-17k.

    Reads HuggingFace-style parquet directories, dispatches to the appropriate
    field-mapping function based on ``data_source``, and appends ``answer_format``
    to every user prompt. The resulting samples are tagged with
    ``agent_name="tool_agent"`` so the multi-turn rollout dispatcher routes
    them through the standard tool agent loop.
    """

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            try:
                dataframe = datasets.load_dataset(parquet_file)["train"]
            except (KeyError, ValueError):
                dataframe = datasets.load_dataset(parquet_file)["test"]

            data_source = "/".join(parquet_file.split("/")[-2:])
            if data_source in ("Maxwell-Jia/AIME_2024", "yentinglin/aime_2025"):
                dataframe = dataframe.map(
                    self.map_fn,
                    fn_kwargs={"data_source": data_source},
                    remove_columns=dataframe.column_names,
                )
            elif data_source == "ByteDance-Seed/BeyondAIME":
                dataframe = dataframe.map(
                    self.map_fn_beyondaime,
                    fn_kwargs={"data_source": data_source},
                    remove_columns=dataframe.column_names,
                )
            else:
                dataframe = dataframe.map(self.map_fn2, num_proc=16)

            # Cast large_string columns to string to keep features schema-aligned
            # when concatenating multiple test sets.
            for col_name in dataframe.column_names:
                if dataframe.features[col_name] == datasets.Value("large_string"):
                    dataframe = dataframe.cast_column(col_name, datasets.Value("string"))
            dataframes.append(dataframe)

        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)
        print(f"dataset len: {len(self.dataframe)}")

    def map_fn(self, row: dict, *, data_source: str = None):
        """AIME-2024 / AIME-2025 schema: ``Problem``/``problem`` + ``Answer``/``answer``."""
        if data_source == "Maxwell-Jia/AIME_2024":
            problem, answer = row["Problem"], row["Answer"]
        elif data_source == "yentinglin/aime_2025":
            problem, answer = row["problem"], row["answer"]
        else:
            raise ValueError(f"Unsupported data_source for map_fn: {data_source}")

        prompt = problem + answer_format
        return {
            "data_source": data_source.split("/")[1].lower(),  # aime_2024 / aime_2025
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "MATH",
            "reward_model": {"ground_truth": str(answer)},
            "agent_name": "tool_agent",
        }

    def map_fn_beyondaime(self, row: dict, *, data_source: str = None):
        """BeyondAIME schema: ``problem`` + ``answer`` (lower-case fields)."""
        problem, answer = row["problem"], row["answer"]
        prompt = problem + answer_format
        return {
            "data_source": data_source.split("/")[1].lower(),
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "MATH",
            "reward_model": {"ground_truth": str(answer)},
            "agent_name": "tool_agent",
        }

    def map_fn2(self, row: dict):
        """Fallback for already-formatted datasets such as DAPO-Math-17k."""
        content = row["prompt"][0]["content"]
        row["prompt"][0]["content"] = content + answer_format
        row["agent_name"] = "tool_agent"
        return row


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------
def compute_score(data_source, solution_str, ground_truth, extra_info):
    """Baseline reward: correctness from math_dapo, with a small bonus that
    encourages tool calls when the answer is wrong (used by PPO/DAPO recipes)."""
    result = math_dapo.compute_score(solution_str, ground_truth, strict_box_verify=True)

    num_turns = extra_info["num_turns"]
    if num_turns is None:
        num_turns = solution_str.count("assistant\n") * 2 + 2

    if result["score"] < 0:
        tool_call_reward = (num_turns - 2) / 2 * 0.1
        result["score"] = min(0, result["score"] + tool_call_reward)
    if result["pred"] is None:
        result["pred"] = ""
    return result


def compute_score_wtool(data_source, solution_str, ground_truth, extra_info):
    """Variant that always adds the tool-call bonus regardless of correctness."""
    result = math_dapo.compute_score(solution_str, ground_truth, strict_box_verify=True)
    num_turns = extra_info["num_turns"]
    tool_call_reward = (num_turns - 2) / 2 * 0.1
    result["score"] += float(tool_call_reward > 0)
    if result["pred"] is None:
        result["pred"] = ""
    return result


def compute_score_wtool_neg(data_source, solution_str, ground_truth, extra_info):
    """Reward used by the DisPPO ReTool main experiment.

    Behaviour:
      - Base correctness reward from ``math_dapo`` with ``incorrect_score=-1``
        (a hard penalty for wrong answers).
      - Tool-call shaping bonus ``(num_turns - 2) / 2 * 0.1``:
          * when the answer is wrong, this bonus is added but capped at 0
            (so it can only reduce the magnitude of the penalty);
          * when the answer is correct, the agent gets ``+1`` extra if it
            actually used the tool at least once.

    This matches the reward used to produce the multi-turn results table
    in the paper.
    """
    result = math_dapo.compute_score(
        solution_str,
        ground_truth,
        strict_box_verify=True,
        incorrect_score=-1,
    )
    num_turns = extra_info["num_turns"]
    tool_call_reward = (num_turns - 2) / 2 * 0.1
    if result["score"] < 0:
        result["score"] = min(0, result["score"] + tool_call_reward)
    else:
        result["score"] += float(tool_call_reward > 0)
    if result["pred"] is None:
        result["pred"] = ""
    return result
