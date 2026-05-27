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

import logging
import os

import torch
from torch import nn, optim
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from verl.utils.device import get_device_name, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outputs_and_unpad
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import masked_mean
from verl.workers.critic import BasePPOCritic
from verl.trainer.ppo import core_algos

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

class DistributionalDataParallelPPOCritic(BasePPOCritic):
    def __init__(self, config, critic_module: nn.Module, critic_optimizer: optim.Optimizer):
        super().__init__(config=config)
        self.critic_module = critic_module
        self.critic_optimizer = critic_optimizer
        self.use_remove_padding = self.config.model.get("use_remove_padding", False)
        print(f"Critic use_remove_padding={self.use_remove_padding}")

        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        self.device_name = get_device_name()
    def _forward_micro_batch(self, micro_batch):
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                )

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                if is_cuda_available:
                    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
                elif is_npu_available:
                    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input
                input_ids_rmpad, indices, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size
                    )

                output = self.critic_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                )

                # 正确提取distributional value head的输出
                if hasattr(self.critic_module, "v_head") or hasattr(self.critic_module, "center_v_head") or hasattr(self.critic_module, "delta_v_head"):
                    # For distributional value head: output[2] shape: [total_nnz, N]
                    if isinstance(output, tuple) and len(output) >= 3:
                        values_rmpad = output[2].squeeze(0)  # [total_nnz, N]
                    else:
                        raise AttributeError(f"Expected tuple output with at least 3 elements, got {type(output)} with length {len(output) if hasattr(output, '__len__') else 'unknown'}")
                else:
                    # Fallback to logits if no v_head (shouldn't happen for distributional)
                    if isinstance(output, tuple) and len(output) >= 1:
                        # If output is a tuple, take the first element (logits)
                        values_rmpad = output[0]
                        values_rmpad = values_rmpad.squeeze(0)
                    elif hasattr(output, 'logits'):
                        values_rmpad = output.logits
                        values_rmpad = values_rmpad.squeeze(0)
                    else:
                        raise AttributeError(f"Model output doesn't have 'logits' attribute. Output type: {type(output)}")
                    
                if self.ulysses_sequence_parallel_size > 1:
                    values_rmpad = gather_outputs_and_unpad(
                        values_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                    )
                # pad it back
                if is_cuda_available:
                    from flash_attn.bert_padding import pad_input
                elif is_npu_available:
                    from transformers.integrations.npu_flash_attention import pad_input
                values = pad_input(values_rmpad, indices, batch, seqlen)  # [B, seqlen, N]
                values = values[:, -response_length - 1 : -1, :]
            else:
                output = self.critic_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                )
                # 正确提取distributional value head的输出
                if hasattr(self.critic_module, "v_head") or hasattr(self.critic_module, "center_v_head") or hasattr(self.critic_module, "delta_v_head"):
                    # For distributional value head: output[2] shape: [B, seqlen, N]
                    if isinstance(output, tuple) and len(output) >= 3:
                        values = output[2]  # [B, seqlen, N]
                    else:
                        raise AttributeError(f"Expected tuple output with at least 3 elements, got {type(output)} with length {len(output) if hasattr(output, '__len__') else 'unknown'}")
                else:
                    # Fallback to logits if no v_head (shouldn't happen for distributional)
                    if isinstance(output, tuple) and len(output) >= 1:
                        # If output is a tuple, take the first element (logits)
                        values = output[0]
                    elif hasattr(output, 'logits'):
                        values = output.logits
                    else:
                        raise AttributeError(f"Model output doesn't have 'logits' attribute. Output type: {type(output)}")
                values = values[:, -response_length - 1 : -1, :]
            return values

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.critic_module, FSDP):
            grad_norm = self.critic_module.clip_grad_norm_(self.config.grad_clip)
        elif isinstance(self.critic_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.critic_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.critic_module.parameters(), max_norm=self.config.grad_clip)

        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.critic_optimizer.zero_grad()
        else:
            self.critic_optimizer.step()
        return grad_norm

    def compute_values(self, data):
        self.critic_module.eval()
        micro_batch_size = data.meta_info["micro_batch_size"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "response_mask", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        values_lst = []
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                values = self._forward_micro_batch(model_inputs)
            values_lst.append(values)
        values = torch.concat(values_lst, dim=0)

        if use_dynamic_bsz:
            values = restore_dynamic_batch(values, batch_idx_list)

        response_mask = data.batch["response_mask"]
        # values: [B, seqlen, N], response_mask: [B, seqlen] -> [B, seqlen, 1]
        response_mask = response_mask.unsqueeze(-1)
        values = values * response_mask  # 只保留 action tokens 的 values
        return values

    def update_critic(self, data):
        self.critic_module.train()
        metrics = {}

        # 对于distributional critic，使用quantile_values和quantile_returns
        select_keys = ["input_ids", "responses", "response_mask", "attention_mask", "position_ids", "quantile_values", "quantile_returns"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        mini_batches = data.split(self.config.ppo_mini_batch_size)

        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.critic_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    quantile_returns = model_inputs["quantile_returns"]
                    quantile_values = model_inputs["quantile_values"]
                    vpreds = self._forward_micro_batch(model_inputs)
                    vf_loss, vf_clipfrac = core_algos.compute_quantile_value_loss(
                        quantile_preds = vpreds,
                        quantile_values = quantile_values,
                        quantile_returns = quantile_returns,
                        response_mask = response_mask,
                        cliprange_value = self.config.cliprange_value,
                        loss_agg_mode = self.config.loss_agg_mode,
                    )
                    if self.config.use_dynamic_bsz:
                        loss = vf_loss * (response_mask.shape[0] / self.config.ppo_mini_batch_size)
                    else:
                        loss = vf_loss / self.gradient_accumulation

                    loss.backward()

                    micro_batch_metrics.update(
                        {
                            "critic/vf_loss": vf_loss.detach().item(),
                            "critic/vf_clipfrac": vf_clipfrac.detach().item(),
                            "critic/vpred_mean": masked_mean(vpreds.mean(dim=-1), response_mask).detach().item(),
                        }
                    )

                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"critic/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.critic_optimizer.zero_grad()
        return metrics
