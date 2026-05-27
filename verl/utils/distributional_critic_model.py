import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional, List, Union
import math


def _init_distributional_valuehead_weights(v_head, init_strategy="normal", initializer_range=0.2):
    """
    初始化 distributional value head 的权重
    
    Args:
        v_head: nn.Linear 层，distributional value head
        init_strategy: 初始化策略，支持 'normal', 'zero', 'xavier', 'sigmoid_friendly', 'bounded_uniform'
        initializer_range: 初始化范围
    """
    if init_strategy == "normal":
        # 对于 distributional value head，每个 quantile 维度都用正态分布初始化
        v_head.weight.data.normal_(mean=0.0, std=initializer_range)
        if v_head.bias is not None:
            v_head.bias.data.zero_()
        print(f"[Info] Distributional value head initialized with normal distribution (std={initializer_range})")
    elif init_strategy == "zero":
        # 零初始化
        v_head.weight.data.zero_()
        if v_head.bias is not None:
            v_head.bias.data.zero_()
        print(f"[Info] Distributional value head initialized with zeros")
    elif init_strategy == "xavier":
        # Xavier/Glorot 初始化
        nn.init.xavier_normal_(v_head.weight.data)
        if v_head.bias is not None:
            v_head.bias.data.zero_()
        print(f"[Info] Distributional value head initialized with Xavier normal")
    elif init_strategy == "sigmoid_friendly":
        # 为了输出在0-1范围，使用小权重初始化，配合sigmoid激活
        # 权重很小，使得初始输出接近sigmoid的线性区域（0.5附近）
        v_head.weight.data.normal_(mean=0.0, std=0.01)
        if v_head.bias is not None:
            # bias初始化为0，这样sigmoid(0) = 0.5，在0-1的中间
            v_head.bias.data.zero_()
        print(f"[Info] Distributional value head initialized for sigmoid activation (0-1 output range)")
    elif init_strategy == "bounded_uniform":
        # 使用均匀分布初始化，权重范围较小
        # 这样即使没有激活函数，输出也倾向于在较小范围内
        bound = initializer_range * 0.5  # 使用更小的范围
        v_head.weight.data.uniform_(-bound, bound)
        if v_head.bias is not None:
            # bias初始化为0.5，这样初始输出会围绕0.5
            v_head.bias.data.fill_(0.5)
        print(f"[Info] Distributional value head initialized with bounded uniform (range: ±{bound}, bias: 0.5)")
    elif init_strategy == "tanh_friendly":
        # 为了配合tanh激活函数，使输出在(-1,1)，然后可以映射到(0,1)
        v_head.weight.data.normal_(mean=0.0, std=0.02)
        if v_head.bias is not None:
            v_head.bias.data.zero_()
        print(f"[Info] Distributional value head initialized for tanh activation (can be mapped to 0-1)")
    else:
        # 默认情况，使用 PyTorch 默认初始化
        print(f"[Info] Distributional value head using default PyTorch initialization")


def load_distributional_delta_valuehead_model(
    local_path,
    torch_dtype,
    model_config,
    trust_remote_code,
    num_quantiles,
    nonneg_transform: str = "softplus",
    v_head_init_strategy: str = "normal",
    v_head_initializer_range: float = 0.2,
    dropout_prob: float = 0.1,
    reward_min: float = 0.0,
    reward_max: float = 1.0,
):
    """
    加载带有"增量分布式 value head"的模型。

    该 value head 预测中间quantile作为基准点，然后预测各个位置相对于中间点的增量delta。
    为保证单调性，使用累积增量的方式：
    - 中间点：如果num_quantiles=51，则预测第26个(index=25)作为base
    - 小于中间点的quantile：从中间点开始累积减少 value = center - cumsum(delta)
    - 大于中间点的quantile：从中间点开始累积增加 value = center + cumsum(delta)
    
    这样确保了 quantile_0 < quantile_1 < ... < quantile_50 的单调递增性质。

    输出形状为 [batch_size, seq_len, num_quantiles]。
    
    Args:
        reward_min: 奖励函数的下限，用于缩放输出范围
        reward_max: 奖励函数的上限，用于缩放输出范围
        
    输出范围将从 sigmoid 的 (0,1) 缩放到 [reward_min, reward_max]
    """
    from transformers import AutoModelForCausalLM
    from torch import nn as torch_nn
    import torch
    import torch.nn.functional as F

    if num_quantiles is None:
        raise ValueError("num_quantiles (分布头输出维度) 必须指定")

    if nonneg_transform not in ("softplus", "exp"):
        raise ValueError(f"nonneg_transform 必须为 'softplus' 或 'exp'，当前为: {nonneg_transform}")

    # 1. 加载主干模型
    module_class = AutoModelForCausalLM

    model = module_class.from_pretrained(
        pretrained_model_name_or_path=local_path,
        torch_dtype=torch_dtype,
        config=model_config,
        attn_implementation="flash_attention_2",
        trust_remote_code=trust_remote_code,
    )

    device = next(model.parameters()).device
    hidden_size = model_config.hidden_size

    # 计算中间点index
    mid_index = num_quantiles // 2
    
    # 2. 构建/替换 center_v_head（预测中间quantile的值）
    if hasattr(model, "center_v_head"):
        existing_center_head = model.center_v_head
        if hasattr(existing_center_head, "out_features") and existing_center_head.out_features == 1:
            model.center_v_head = model.center_v_head.to(torch_dtype)
        else:
            model.center_v_head = torch_nn.Linear(hidden_size, 1, bias=False).to(
                dtype=torch_dtype, device=device
            )
            _init_distributional_valuehead_weights(
                model.center_v_head, v_head_init_strategy, v_head_initializer_range
            )
    else:
        model.center_v_head = torch_nn.Linear(hidden_size, 1, bias=False).to(
            dtype=torch_dtype, device=device
        )
        _init_distributional_valuehead_weights(model.center_v_head, v_head_init_strategy, v_head_initializer_range)

    # 3. 构建/替换 delta_v_head（预测相对于中间点的增量）
    # 输出维度为 num_quantiles-1 (除了中间点外的所有quantile的delta)
    delta_dim = num_quantiles - 1
    if hasattr(model, "delta_v_head"):
        existing_delta_head = model.delta_v_head
        if hasattr(existing_delta_head, "out_features") and existing_delta_head.out_features == delta_dim:
            model.delta_v_head = model.delta_v_head.to(torch_dtype)
        else:
            model.delta_v_head = torch_nn.Linear(hidden_size, delta_dim, bias=False).to(
                dtype=torch_dtype, device=device
            )
            _init_distributional_valuehead_weights(
                model.delta_v_head, v_head_init_strategy, v_head_initializer_range
            )
    else:
        model.delta_v_head = torch_nn.Linear(hidden_size, delta_dim, bias=False).to(
            dtype=torch_dtype, device=device
        )
        _init_distributional_valuehead_weights(model.delta_v_head, v_head_init_strategy, v_head_initializer_range)

    # 4. 添加 v_head 属性用于兼容性检查（指向 center_v_head）
    model.v_head = model.center_v_head
    model.value_dropout = torch_nn.Dropout(p=dropout_prob)
    
    # 5. 保存配置到模型属性中
    model._delta_config = {
        'num_quantiles': num_quantiles,
        'nonneg_transform': nonneg_transform,
        'mid_index': mid_index,
        'reward_min': reward_min,
        'reward_max': reward_max,
    }
    print(f"[DeltaValueHead] 📊 Output range: [{reward_min}, {reward_max}]")
    
    def _try_load_head_weights(self, ckpt_dir: str):
        import os, glob, torch
        try:
            from safetensors.torch import load_file as safe_load
        except Exception:
            safe_load = None

        cand = []
        cand += sorted(glob.glob(os.path.join(ckpt_dir, "model.safetensors")))
        cand += sorted(glob.glob(os.path.join(ckpt_dir, "model-*.safetensors")))
        cand += sorted(glob.glob(os.path.join(ckpt_dir, "pytorch_model.bin")))
        cand += sorted(glob.glob(os.path.join(ckpt_dir, "pytorch_model-*.bin")))

        if not cand:
            print(f"[DeltaValueHead] ⚠️ No weight file found in {ckpt_dir}, heads use fresh init.")
            return

        head_tensors = {}
        wanted = {"center_v_head.weight", "delta_v_head.weight", "v_head.weight"}

        for f in cand:
            try:
                if f.endswith(".safetensors") and safe_load is not None:
                    sd = safe_load(f)
                else:
                    sd = torch.load(f, map_location="cpu")
            except Exception:
                continue
            for k in wanted:
                if k in sd and k not in head_tensors:
                    head_tensors[k] = sd[k]
            if "center_v_head.weight" in head_tensors and "delta_v_head.weight" in head_tensors:
                break

        loaded = []
        with torch.no_grad():
            # center: 优先使用新键，其次回退到老的 v_head.weight
            w_center = head_tensors.get("center_v_head.weight", None)
            if w_center is None:
                w_center = head_tensors.get("v_head.weight", None)

            if w_center is not None and hasattr(self, "center_v_head"):
                if w_center.shape == self.center_v_head.weight.shape:
                    self.center_v_head.weight.copy_(w_center.to(self.center_v_head.weight.dtype))
                    loaded.append("center_v_head")
                else:
                    print(f"[DeltaValueHead] ⚠️ center_v_head weight shape mismatch: "
                          f"ckpt {tuple(w_center.shape)} vs module {tuple(self.center_v_head.weight.shape)}")

            w_delta = head_tensors.get("delta_v_head.weight", None)
            if w_delta is not None and hasattr(self, "delta_v_head"):
                if w_delta.shape == self.delta_v_head.weight.shape:
                    self.delta_v_head.weight.copy_(w_delta.to(self.delta_v_head.weight.dtype))
                    loaded.append("delta_v_head")
                else:
                    print(f"[DeltaValueHead] ⚠️ delta_v_head weight shape mismatch: "
                          f"ckpt {tuple(w_delta.shape)} vs module {tuple(self.delta_v_head.weight.shape)}")

        if loaded:
            print(f"[DeltaValueHead] ✅ Loaded head weights: {', '.join(loaded)}")
        else:
            print(f"[DeltaValueHead] ⚠️ No matching head weights found, heads use fresh init.")
            
    _try_load_head_weights(model, local_path)

    # 6. 保存原始 forward
    original_forward = model.forward

    # 7. 定义新的 forward：返回 (logits, None, values)
    def delta_distributional_forward(self, *args, **kwargs):
        # 从模型配置中读取参数
        config = self._delta_config
        num_quantiles = config['num_quantiles']
        nonneg_transform = config['nonneg_transform']
        mid_index = config['mid_index']
        reward_min = config['reward_min']
        reward_max = config['reward_max']
        reward_range = reward_max - reward_min

        # 读取 mask，用于变长序列支持
        attention_mask = kwargs.get("attention_mask", None)

        if hasattr(self, "model") and hasattr(self, "lm_head"):
            model_outputs = self.model(*args, **kwargs)

            if hasattr(model_outputs, "last_hidden_state"):
                hidden_states = model_outputs.last_hidden_state
            elif isinstance(model_outputs, torch.Tensor):
                hidden_states = model_outputs
            else:
                raise ValueError(f"Cannot extract hidden states from model outputs of type {type(model_outputs)}")

            logits = self.lm_head(hidden_states)

        else:
            outputs = original_forward(*args, **kwargs)

            if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
                hidden_states = outputs.hidden_states[-1]
            elif hasattr(outputs, "last_hidden_state"):
                hidden_states = outputs.last_hidden_state
            else:
                raise ValueError("Cannot extract hidden states from model outputs")

            logits = outputs.logits
            
        dropped = self.value_dropout(hidden_states)

        # 计算中间quantile的值（基准点）
        center_values = self.center_v_head(dropped)  # [B, T, 1]

        # 计算相对于中间点的原始增量
        raw_deltas = self.delta_v_head(dropped)      # [B, T, num_quantiles-1]

        # 非负映射
        if nonneg_transform == "softplus":
            nonneg_deltas = F.softplus(raw_deltas)
        else:  # "exp"
            nonneg_deltas = torch.exp(raw_deltas)

        # 变长序列：将 padding 部分置零
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                raise ValueError(
                    f"attention_mask 维度应为 2 ([batch, seq_len])，当前为 {attention_mask.dim()}"
                )
            mask = attention_mask.to(dtype=center_values.dtype, device=center_values.device).unsqueeze(-1)
            center_values = center_values * mask
            nonneg_deltas = nonneg_deltas * mask

        # 构建完整的 quantile 值序列
        # ====== 将 Q 归一化到 [reward_min, reward_max] 的 Δ-cumsum 方案 ======
        B, T, _ = center_values.shape
        device = center_values.device
        dtype = center_values.dtype
        eps = 1e-12

        # 中点值：sigmoid 输出 (0,1)，然后缩放到 [reward_min, reward_max]
        # center_value = reward_min + reward_range * sigmoid(raw_output)
        center_prob = reward_min + reward_range * torch.sigmoid(center_values).squeeze(-1)  # [B, T]
        
        left_count  = mid_index
        right_count = (num_quantiles - 1) - mid_index

        # 切分非负增量
        left_deltas  = nonneg_deltas[:, :, :left_count]                   # [B, T, L]
        right_deltas = nonneg_deltas[:, :, left_count:]                   # [B, T, R]

        def _alloc_cumsum(deltas, total):                                 # deltas: [B,T,K], total: [B,T]
            if deltas.numel() == 0:
                return deltas
            # 不做归一化，直接使用原始值进行累积
            w = deltas.to(torch.float32)  # 转换为float32确保精度
            return w.cumsum(dim=-1).to(dtype)  # 回到原 dtype
        
        # 左侧从中点向左：flip 累积后再 flip 回来
        if left_count > 0:
            left_cum = _alloc_cumsum(left_deltas.flip(-1), center_prob).flip(-1)
            left_vals = center_prob.unsqueeze(-1) - left_cum   # [B,T,L]
            # left_vals = torch.clamp(center_prob.unsqueeze(-1) - left_cum, 0.0, 1.0)   # [B,T,L]
        else:
            left_vals = center_prob.new_zeros(B, T, 0)

        # 中点
        mid_vals = center_prob.unsqueeze(-1)                                            # [B,T,1]

        # 右侧从中点向右：正向累积
        if right_count > 0:
            right_cum = _alloc_cumsum(right_deltas, 1.0 - center_prob)
            right_vals = center_prob.unsqueeze(-1) + right_cum  # [B,T,R]
        else:
            right_vals = center_prob.new_zeros(B, T, 0)

        # 拼接（无原地写入），并保证内存连续
        values = torch.cat([left_vals, mid_vals, right_vals], dim=-1).contiguous()     # [B,T,K]

        # 可选：mask 放在最后一步一次性应用（避免对参与梯度的中间量做原地改）
        if attention_mask is not None:
            mask = attention_mask.to(dtype=values.dtype, device=values.device).unsqueeze(-1)  # [B,T,1]
            values = values * mask
        
        return (logits, None, values)


    import types as _types
    model.forward = _types.MethodType(delta_distributional_forward, model)

    return model


# =============================================================================
# NC-QR-DQN: Non-Crossing Quantile Regression DQN
# =============================================================================
# 论文: "Non-Crossing Quantile Regression for Distributional Reinforcement Learning"
# 
# 核心公式:
#   q_i(s,a) = β(s,a) + α(s,a) · ψ(Σ_{j=1}^{i} φ_j(s,a)),  i=1,...,N
#
# 其中:
#   - φ_j: Softmax 输出，满足 φ_j > 0 且 Σφ_j = 1
#   - u_i = Σ_{j=1}^{i} φ_j: 累积分位位置，0 < u_1 < u_2 < ... < u_N = 1
#   - ψ: 单调递增映射函数 (identity 或 logit)
#   - α > 0: 分布跨度/尺度因子 (通过 Softplus 保证正值)
#   - β ∈ R: 分布中心/平移因子
#
# 为什么严格保证 non-crossing (q_{i+1} > q_i):
#   1. φ_{i+1} > 0 => u_{i+1} > u_i
#   2. ψ 单调递增 => ψ(u_{i+1}) > ψ(u_i)
#   3. α > 0
#   因此: q_{i+1} - q_i = α · (ψ(u_{i+1}) - ψ(u_i)) > 0
# =============================================================================

