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

"""
Batch reward scoring aligned with eval_multisample.sh (Qwen2.5-Math eval pipeline).

Uses eval/libs/grader.py and eval/libs/parser.py for answer extraction and grading,
ensuring identical behavior to the standalone evaluation script.
"""

import logging
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from functools import lru_cache

# 将 recipe/disppo/ 加入 sys.path，以便 import eval_grader / eval_parser
# 兼容 importlib 动态加载（__file__ 可能是相对路径）
try:
    _RECIPE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _RECIPE_DIR = os.path.dirname(os.path.abspath("recipe/disppo/reward_function_batch.py"))
if not os.path.exists(os.path.join(_RECIPE_DIR, "eval_grader.py")):
    # fallback: 尝试从 cwd 构建路径
    _RECIPE_DIR = os.path.abspath("recipe/disppo")
if _RECIPE_DIR not in sys.path:
    sys.path.insert(0, _RECIPE_DIR)

from eval_grader import math_equal
from eval_parser import extract_answer, strip_string

LOGGER = logging.getLogger(__name__)
MAX_WORKERS = 32
# 限制 ProcessPoolExecutor 的 worker 数，避免在 Ray actor 中
# fork 过多进程导致内存爆炸和 futex 死锁
_MATH_GRADER_MAX_WORKERS = min(8, os.cpu_count() or 8)

# data_source 值 -> 走 math_grader 路径的集合
_MATH_GRADER_SOURCES = {
    "math_grader", "math500", "college_math", "minerva_math", "olympiadbench",
    "math", "gsm8k", "svamp", "asdiv", "mawps", "tabmwp", "gaokao2023en",
}
_MATH_GRADER_PREFIX = "math_grader/"

# eval_multisample 中 extract_answer 不 strip 的数据集
STRIP_EXCEPTIONS = {"carp_en", "minerva_math"}


def _is_math_grader_source(ds: str) -> bool:
    """判断 data_source 是否走 math_grader 路径。"""
    return ds in _MATH_GRADER_SOURCES or ds.startswith(_MATH_GRADER_PREFIX)



def _ds_to_data_name(ds: str) -> str:
    """从 data_source 提取 data_name。"""
    if "/" in ds:
        return ds.split("/", 1)[1]
    return ds


@lru_cache(maxsize=1)
def _get_default_compute_score() -> Callable[..., object]:
    """Lazily import VERL default reward scorer to avoid module import side effects."""
    from verl.utils.reward_score import default_compute_score

    return default_compute_score



def _score_single_item(args: tuple) -> dict:
    """Worker function for ProcessPoolExecutor.

    Aligned with eval_multisample.sh:
      - pred: extract_answer(response) -> strip_string(pred)
      - gt:   strip_string(ground_truth)
        Note: VERL parquet's groundtruth is already the answer string,
        so we only need strip_string (NOT extract_answer which would
        incorrectly parse it as model output).
      - compare: math_equal(pred, gt)
    """
    solution_str, ground_truth, data_name = args

    pred = ""
    correct = False

    try:
        # 1. 提取 prediction — 对齐 run_execute (parser.py:729-744)
        pred = extract_answer(solution_str, data_name=data_name)
        if pred:
            pred = strip_string(pred, skip_unit=data_name in STRIP_EXCEPTIONS)
        else:
            pred = ""

        # 2. 规范化 ground_truth
        # VERL parquet 的 groundtruth 已经是答案字符串（不是完整 solution），
        # 只需 strip_string 规范化格式（去 $, \left/\right, 空格等）
        gt_text = str(ground_truth).strip()
        if data_name in STRIP_EXCEPTIONS:
            gt_processed = gt_text
        else:
            gt_processed = strip_string(gt_text)

        # 3. 使用 eval/libs/grader.py 的 math_equal 进行判等
        if pred:
            correct = math_equal(pred, gt_processed, timeout=True)
    except Exception:
        LOGGER.exception("[eval_grader] Error during scoring for data_name=%s", data_name)
        correct = False

    reward = 1.0 if correct else 0.0
    return {"score": reward, "acc": correct, "pred": pred}



def _math_grader_batch(
    solution_strs: list,
    ground_truths: list,
    data_names: list,
    max_workers: int = None,
    per_item_timeout: float = 3.0,
) -> list:
    """Parallel batch evaluation using ProcessPoolExecutor with eval grader."""
    n = len(solution_strs)
    if n <= 4:
        return [
            _score_single_item((sol, gt, dn))
            for sol, gt, dn in zip(solution_strs, ground_truths, data_names)
        ]

    work_items = [
        (sol, gt, dn)
        for sol, gt, dn in zip(solution_strs, ground_truths, data_names)
    ]

    results = [{"score": 0.0, "acc": False, "pred": ""}] * n

    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_score_single_item, item): idx
                for idx, item in enumerate(work_items)
            }

            for future in futures:
                idx = futures[future]
                try:
                    results[idx] = future.result(timeout=per_item_timeout)
                except FuturesTimeoutError:
                    LOGGER.warning(
                        "[eval_grader_batch] Item %d timed out after %.1fs",
                        idx, per_item_timeout,
                    )
                    results[idx] = {"score": 0.0, "acc": False, "pred": ""}
                except Exception:
                    LOGGER.exception(
                        "[eval_grader_batch] Item %d raised an exception", idx
                    )
                    results[idx] = {"score": 0.0, "acc": False, "pred": ""}
    except Exception:
        LOGGER.exception("[eval_grader_batch] Pool execution failed, falling back to sequential")
        results = [
            _score_single_item(item) for item in work_items
        ]

    return results



def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    """Batch reward scoring aligned with eval_multisample.sh.

    Uses eval/libs/grader.py math_equal and eval/libs/parser.py extract_answer
    for answer extraction and grading, ensuring identical behavior.

    Args:
        data_sources: List of data source identifiers.
        solution_strs: List of model output strings.
        ground_truths: List of ground truth answers.
        extra_infos: List of extra information dicts.
        **kwargs: Additional keyword arguments.

    Returns:
        List of score results, in the same order as inputs.
    """
    n = len(data_sources)
    results = [None] * n

    # --- 1. 分流: math_grader vs others ---
    mg_indices = []
    mg_solutions = []
    mg_ground_truths = []
    mg_data_names = []

    other_indices = []

    for i, ds in enumerate(data_sources):
        if _is_math_grader_source(ds):
            mg_indices.append(i)
            mg_solutions.append(solution_strs[i])
            mg_ground_truths.append(ground_truths[i])
            mg_data_names.append(_ds_to_data_name(ds))
        else:
            other_indices.append(i)

    # --- 2. math_grader batch (ProcessPoolExecutor，使用 eval grader) ---
    if mg_indices:
        try:
            mg_results = _math_grader_batch(
                solution_strs=mg_solutions,
                ground_truths=mg_ground_truths,
                data_names=mg_data_names,
                max_workers=_MATH_GRADER_MAX_WORKERS,
            )
            for idx, res in zip(mg_indices, mg_results):
                results[idx] = res
        except Exception:
            LOGGER.exception(
                "[reward_function_batch] eval_grader batch failed, "
                "falling back to per-item scoring for %d items", len(mg_indices),
            )
            other_indices.extend(mg_indices)

    # --- 3. 其余 data_source 用 ThreadPoolExecutor 并行 ---
    if other_indices:
        supported_kwargs = {}
        for key in ("sandbox_fusion_url", "concurrent_semaphore", "memory_limit_mb"):
            if key in kwargs:
                supported_kwargs[key] = kwargs[key]

        default_compute_score = _get_default_compute_score()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for i in other_indices:
                if results[i] is not None:
                    continue
                future = executor.submit(
                    default_compute_score,
                    data_sources[i],
                    solution_strs[i],
                    ground_truths[i],
                    extra_infos[i],
                    **supported_kwargs,
                )
                futures[future] = i

            for future in futures:
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception:
                    LOGGER.exception(
                        "[reward_function_batch] Item %d (%s) failed",
                        idx, data_sources[idx],
                    )
                    results[idx] = 0.0

    return results
