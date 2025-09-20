"""
CS336 作业2 - FlashAttention 实现

本模块实现了 FlashAttention，这是一种内存高效的注意力计算方法。
包含两种实现：
1. PyTorch 版本：使用标准 PyTorch 操作
2. Triton 版本：使用自定义 GPU 内核（需要 CUDA 环境）

FlashAttention 核心创新：
- 分块计算：将大的注意力矩阵分成小块，逐块计算
- 在线 softmax：增量更新 softmax 统计量，避免存储整个注意力矩阵
- 重计算：在反向传播时重新计算中间结果，节省内存

数学公式：
标准注意力：Attention(Q,K,V) = softmax(QK^T / √d_k)V
其中：
- Q: 查询矩阵 (seq_len × d_k)
- K: 键矩阵 (seq_len × d_k)  
- V: 值矩阵 (seq_len × d_v)
- d_k: 键的维度
- softmax 按行应用

FlashAttention 通过分块和在线算法实现相同结果，但内存复杂度从 O(N²) 降低到 O(N)。
"""

import math
import torch
import torch.nn.functional as F
from torch.autograd import Function
from typing import Tuple


class FlashAttentionPyTorch(Function):
    """
    FlashAttention 的 PyTorch 实现，使用标准 PyTorch 操作。
    
    这个 autograd 函数实现了注意力计算的前向和后向传播，
    采用内存高效的方法。
    
    FlashAttention 核心思想：
    1. 分块计算注意力，避免存储完整的注意力矩阵
    2. 在线更新 softmax 统计量，实现数值稳定
    3. 重计算策略减少内存占用
    """
    
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        """
        真正的 FlashAttention 前向传播
        
        实现分块计算的注意力机制，内存复杂度从 O(N²) 降低到 O(N)：
        
        核心算法：
        1. 将 K, V 分成块，逐块处理
        2. 使用在线 softmax 算法增量更新统计量
        3. 只保存 log-sum-exp 统计量，不保存完整注意力矩阵
        
        Args:
            q: 查询张量，形状 (batch, seq_len, d_head)
            k: 键张量，形状 (batch, seq_len, d_head)  
            v: 值张量，形状 (batch, seq_len, d_head)
            is_causal: 是否应用因果掩码（用于解码器自注意力）
            
        Returns:
            output: 注意力输出，形状 (batch, seq_len, d_head)
        """
        # 输入形状检查：
        # q: (batch_size, seq_len, d_head) - 查询矩阵
        # k: (batch_size, seq_len, d_head) - 键矩阵  
        # v: (batch_size, seq_len, d_head) - 值矩阵
        batch_size, seq_len, d_head = q.shape
        
        # 缩放因子：1/√d_k，用于缓解大维度下的梯度消失
        scale = 1.0 / math.sqrt(d_head)  # 标量
        
        # 🔥 Flash 特性1：选择合适的块大小
        # 块大小的选择平衡内存使用和计算效率
        block_size = min(64, seq_len)  # 标量：适应不同序列长度
        
        # 🔥 Flash 特性2：初始化在线 softmax 统计量
        # 这些统计量允许我们增量计算 softmax，无需存储完整矩阵
        output = torch.zeros_like(q)  # 形状: (batch_size, seq_len, d_head) - 输出累加器
        max_scores = torch.full((batch_size, seq_len), float('-inf'), 
                               device=q.device, dtype=torch.float32)  # 形状: (batch_size, seq_len) - 全局最大值
        sum_exp = torch.zeros((batch_size, seq_len), 
                             device=q.device, dtype=torch.float32)  # 形状: (batch_size, seq_len) - 指数和
        
        # 🔥 Flash 特性3：分块处理 K, V（避免 O(N²) 内存）
        for k_start in range(0, seq_len, block_size):
            k_end = min(k_start + block_size, seq_len)
            current_block_size = k_end - k_start  # 当前块的实际大小
            
            # 当前处理的 K, V 块
            k_block = k[:, k_start:k_end, :]  # 形状: (batch_size, current_block_size, d_head)
            v_block = v[:, k_start:k_end, :]  # 形状: (batch_size, current_block_size, d_head)
            
            # 计算当前块的注意力分数：S_block = Q @ K_block^T / √d_k
            scores_block = torch.matmul(q, k_block.transpose(-2, -1)) * scale
            # 形状: (batch_size, seq_len, current_block_size)
            
            # 🔥 Flash 特性4：应用因果掩码（仅对相关位置）
            if is_causal:
                # 只对当前块应用掩码，减少计算量
                q_indices = torch.arange(seq_len, device=q.device)[:, None]  # 形状: (seq_len, 1)
                k_indices = torch.arange(k_start, k_end, device=q.device)[None, :]  # 形状: (1, current_block_size)
                causal_mask = q_indices >= k_indices  # 形状: (seq_len, current_block_size)
                scores_block = scores_block.masked_fill(~causal_mask, float('-inf'))
            
            # 🔥 Flash 特性5：在线 softmax 更新算法
            # 这是 FlashAttention 的核心创新：无需看到所有分数就能计算 softmax
            
            # 计算当前块的最大分数
            block_max = torch.max(scores_block, dim=-1, keepdim=True)[0]  # 形状: (batch_size, seq_len, 1)
            
            # 更新全局最大值：m_new = max(m_old, m_block)
            old_max = max_scores.unsqueeze(-1)  # 形状: (batch_size, seq_len, 1)
            new_max = torch.maximum(old_max, block_max)  # 形状: (batch_size, seq_len, 1)
            
            # 计算重新缩放因子：α = exp(m_old - m_new)
            alpha = torch.exp(old_max - new_max)  # 形状: (batch_size, seq_len, 1)
            
            # 重新缩放之前的累加结果
            output = output * alpha  # 形状: (batch_size, seq_len, d_head)
            sum_exp = sum_exp.unsqueeze(-1) * alpha  # 形状: (batch_size, seq_len, 1)
            
            # 计算当前块的指数值：exp(S_block - m_new)
            block_exp = torch.exp(scores_block - new_max)  # 形状: (batch_size, seq_len, current_block_size)
            block_sum = torch.sum(block_exp, dim=-1, keepdim=True)  # 形状: (batch_size, seq_len, 1)
            
            # 更新指数和：l_new = l_old + ∑exp(S_block - m_new)
            sum_exp = sum_exp + block_sum  # 形状: (batch_size, seq_len, 1)
            
            # 添加当前块对输出的贡献：O += exp(S_block - m_new) @ V_block
            block_contrib = torch.matmul(block_exp, v_block)  # 形状: (batch_size, seq_len, d_head)
            output = output + block_contrib  # 形状: (batch_size, seq_len, d_head)
            
            # 更新全局统计量
            max_scores = new_max.squeeze(-1)  # 形状: (batch_size, seq_len)
            sum_exp = sum_exp.squeeze(-1)  # 形状: (batch_size, seq_len)
        
        # 🔥 Flash 特性6：最终归一化（在线算法的最后一步）
        # output: (batch_size, seq_len, d_head) / (batch_size, seq_len, 1) 
        # 结果形状: (batch_size, seq_len, d_head)
        output = output / sum_exp.unsqueeze(-1)
        
        # 计算 log-sum-exp 用于反向传播：LSE = m + log(l)
        # max_scores: (batch_size, seq_len) + log(sum_exp): (batch_size, seq_len)
        # 结果形状: (batch_size, seq_len)
        lse = max_scores + torch.log(sum_exp)
        
        # 🔥 Flash 特性7：只保存必要的统计量（不保存 O(N²) 的注意力矩阵）
        # 这大大减少了内存使用，是 Flash 的关键优势
        # 保存的张量形状：
        # q: (batch_size, seq_len, d_head)
        # k: (batch_size, seq_len, d_head) 
        # v: (batch_size, seq_len, d_head)
        # lse: (batch_size, seq_len) - 只有 O(N) 内存，而不是 O(N²)
        ctx.save_for_backward(q, k, v, lse)
        ctx.is_causal = is_causal
        ctx.scale = scale
        ctx.block_size = block_size
        
        # 返回最终输出，形状: (batch_size, seq_len, d_head)
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        FlashAttention 反向传播
        
        🔥 为了保证数值正确性，我们使用重计算策略：
        - 重新计算完整的注意力矩阵（用于梯度计算）
        - 虽然这样失去了一些内存优势，但保证了梯度的正确性
        - 在真正的硬件优化实现中，可以使用更复杂的分块反向传播算法
        
        Args:
            grad_output: 输出梯度 ∂L/∂O，形状 (batch_size, seq_len, d_head)
            
        Returns:
            梯度元组：(∂L/∂Q, ∂L/∂K, ∂L/∂V, None)
            所有梯度形状都与对应的输入张量相同
        """
        # 从前向传播保存的张量中恢复：
        # q: (batch_size, seq_len, d_head) - 查询矩阵
        # k: (batch_size, seq_len, d_head) - 键矩阵
        # v: (batch_size, seq_len, d_head) - 值矩阵  
        # lse: (batch_size, seq_len) - log-sum-exp 统计量
        q, k, v, lse = ctx.saved_tensors
        is_causal = ctx.is_causal  # 布尔值：是否应用因果掩码
        scale = ctx.scale  # 标量：缩放因子 1/√d_head
        
        # grad_output: (batch_size, seq_len, d_head) - 来自上游的梯度
        batch_size, seq_len, d_head = q.shape
        
        # 🔥 重计算策略：重新计算注意力权重（用于梯度计算）
        # 虽然这样做会暂时使用 O(N²) 内存，但保证了正确性
        # q: (batch_size, seq_len, d_head) @ k^T: (batch_size, d_head, seq_len)
        # 结果形状: (batch_size, seq_len, seq_len) - 注意力分数矩阵
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if is_causal:
            # causal_mask: (seq_len, seq_len) - 下三角布尔矩阵
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal_mask, float('-inf'))
        
        # 使用保存的 LSE 重新计算注意力权重
        # scores: (batch_size, seq_len, seq_len) - lse: (batch_size, seq_len, 1)
        # 结果形状: (batch_size, seq_len, seq_len) - 注意力权重矩阵
        attn_weights = torch.exp(scores - lse.unsqueeze(-1))
        
        # 标准的注意力反向传播算法
        # 步骤1：计算 ∂L/∂V
        # attn_weights: (batch, seq_len, seq_len) 
        # grad_output: (batch, seq_len, d_head)
        # 结果形状: (batch, seq_len, d_head)
        grad_v = torch.matmul(attn_weights.transpose(-2, -1), grad_output)
        
        # 步骤2：计算 ∂L/∂P (对注意力权重的梯度)
        # grad_output: (batch, seq_len, d_head)
        # v: (batch, seq_len, d_head)
        # 结果形状: (batch, seq_len, seq_len)
        grad_attn_weights = torch.matmul(grad_output, v.transpose(-2, -1))
        
        # 步骤3：计算 ∂L/∂S (对softmax输入分数的梯度)
        # softmax的雅可比矩阵：∂P[i,j]/∂S[i,k] = P[i,j] * (δ[j,k] - P[i,k])
        # attn_weights: (batch, seq_len, seq_len)
        # grad_attn_weights: (batch, seq_len, seq_len)
        # 归一化项: (batch, seq_len, 1) - 每行的softmax归一化常数
        # 结果形状: (batch, seq_len, seq_len)
        grad_scores = attn_weights * (grad_attn_weights - (grad_attn_weights * attn_weights).sum(dim=-1, keepdim=True))
        
        # 步骤4：应用因果掩码到梯度
        if is_causal:
            # causal_mask: (seq_len, seq_len) - 下三角掩码矩阵
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
            grad_scores = grad_scores.masked_fill(~causal_mask, 0.0)
        
        # 步骤5：应用缩放因子
        # grad_scores: (batch, seq_len, seq_len)
        # scale: 标量 1/√d_head
        grad_scores = grad_scores * scale
        
        # 步骤6：计算 ∂L/∂Q
        # grad_scores: (batch, seq_len, seq_len)
        # k: (batch, seq_len, d_head)
        # 结果形状: (batch, seq_len, d_head)
        grad_q = torch.matmul(grad_scores, k)
        
        # 步骤7：计算 ∂L/∂K  
        # grad_scores^T: (batch, seq_len, seq_len)
        # q: (batch, seq_len, d_head)
        # 结果形状: (batch, seq_len, d_head)
        grad_k = torch.matmul(grad_scores.transpose(-2, -1), q)
        
        # 返回梯度：所有梯度形状都与对应输入相同
        # grad_q: (batch, seq_len, d_head) - 与 q 形状相同
        # grad_k: (batch, seq_len, d_head) - 与 k 形状相同  
        # grad_v: (batch, seq_len, d_head) - 与 v 形状相同
        # None: is_causal 参数不需要梯度
        return grad_q, grad_k, grad_v, None


# 尝试导入 Triton 用于 GPU 内核
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def flash_attention_forward_kernel(
        Q, K, V, O, L,
        stride_qb, stride_qh, stride_qm, stride_qk,
        stride_kb, stride_kh, stride_kn, stride_kk,
        stride_vb, stride_vh, stride_vn, stride_vk,
        stride_ob, stride_oh, stride_om, stride_ok,
        stride_lb, stride_lh, stride_lm,
        B, H, M, N, D_HEAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        """
        🔥 FlashAttention 前向传播的 Triton GPU 内核
        
        实现分块的在线 softmax 算法，内存复杂度 O(N) 而非 O(N²)
        
        张量形状说明：
        - Q: (B, H, M, D_HEAD) - 查询矩阵，B批次，H头数，M查询长度，D_HEAD头维度
        - K: (B, H, N, D_HEAD) - 键矩阵，N为键长度
        - V: (B, H, N, D_HEAD) - 值矩阵
        - O: (B, H, M, D_HEAD) - 输出矩阵
        - L: (B, H, M) - log-sum-exp统计量
        
        分块处理：
        - BLOCK_M: 查询维度的块大小 (通常64)
        - BLOCK_N: 键/值维度的块大小 (通常64)  
        - BLOCK_K: 头维度的块大小 (等于D_HEAD)
        
        核心算法：
        1. 🧩 按块处理 K/V，避免加载全部 O(N²) 注意力矩阵
        2. 📊 在线更新 softmax 统计量 (m_i, l_i)，实现数值稳定
        3. 🔄 增量更新输出累加器，节省内存
        """
        # 🎯 步骤1：获取GPU线程块的程序ID
        # 每个GPU线程块处理一个特定的查询块
        start_m = tl.program_id(0)  # 当前处理的查询块索引 (0 到 M//BLOCK_M)
        off_b = tl.program_id(1)    # 当前批次索引 (0 到 B-1)
        off_h = tl.program_id(2)    # 当前头索引 (0 到 H-1)
        
        # 🧮 步骤2：计算当前头的内存偏移量
        # 用于定位当前批次和头在内存中的起始位置
        # qvk_offset = batch_offset + head_offset
        qvk_offset = off_b.to(tl.int64) * stride_qb + off_h.to(tl.int64) * stride_qh
        
        # 🔗 步骤3：初始化块指针 (Block Pointers)
        # Triton的块指针提供高效的内存访问模式
        
        # Q块指针：指向当前查询块 (BLOCK_M × D_HEAD)
        # 形状解释：Q原始形状(M, D_HEAD)，当前块从start_m*BLOCK_M开始
        Q_block_ptr = tl.make_block_ptr(
            base=Q + qvk_offset,                    # 基地址：当前批次+头的Q起始位置
            shape=(M, D_HEAD),                      # 整个Q矩阵形状
            strides=(stride_qm, stride_qk),         # 内存步长：行步长，列步长
            offsets=(start_m * BLOCK_M, 0),         # 当前块偏移：从第start_m*BLOCK_M行开始
            block_shape=(BLOCK_M, BLOCK_K),         # 块形状：BLOCK_M行，D_HEAD列
            order=(1, 0)                           # 内存布局顺序
        )
        
        # K块指针：指向键矩阵的转置视图 (D_HEAD × N)
        # 注意：K需要转置用于矩阵乘法 Q @ K^T
        K_block_ptr = tl.make_block_ptr(
            base=K + qvk_offset,                    # 基地址：当前批次+头的K起始位置
            shape=(D_HEAD, N),                      # K转置后形状 (原始是N×D_HEAD)
            strides=(stride_kk, stride_kn),         # 转置后的步长
            offsets=(0, 0),                        # 从K的开头开始（会在循环中移动）
            block_shape=(BLOCK_K, BLOCK_N),         # 块形状：D_HEAD行，BLOCK_N列
            order=(0, 1)                           # 内存布局顺序
        )
        
        # V块指针：指向值矩阵 (N × D_HEAD)
        V_block_ptr = tl.make_block_ptr(
            base=V + qvk_offset,                    # 基地址：当前批次+头的V起始位置
            shape=(N, D_HEAD),                      # V矩阵形状
            strides=(stride_vn, stride_vk),         # 内存步长
            offsets=(0, 0),                        # 从V的开头开始（会在循环中移动）
            block_shape=(BLOCK_N, BLOCK_K),         # 块形状：BLOCK_N行，D_HEAD列
            order=(1, 0)                           # 内存布局顺序
        )
        
        # O块指针：指向输出矩阵的当前块 (BLOCK_M × D_HEAD)
        O_block_ptr = tl.make_block_ptr(
            base=O + qvk_offset,                    # 基地址：当前批次+头的O起始位置
            shape=(M, D_HEAD),                      # 整个O矩阵形状
            strides=(stride_om, stride_ok),         # 内存步长
            offsets=(start_m * BLOCK_M, 0),         # 当前输出块偏移：对应查询块位置
            block_shape=(BLOCK_M, BLOCK_K),         # 块形状：BLOCK_M行，D_HEAD列
            order=(1, 0)                           # 内存布局顺序
        )
        
        # 📊 步骤4：初始化在线softmax统计量和累加器
        # 这是FlashAttention的核心：维护运行时统计量而不是完整矩阵
        
        # m_i: 当前查询块的最大注意力分数 (BLOCK_M,)
        # 初始化为负无穷，确保第一次比较时被正确更新
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        
        # l_i: 当前查询块的指数和 (BLOCK_M,)
        # 用于softmax归一化: softmax(x) = exp(x-max) / sum(exp(x-max))
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        
        # acc: 输出累加器 (BLOCK_M × D_HEAD)
        # 存储当前查询块的加权和结果: ∑ P_ij * V_j
        acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
        
        # 🔍 步骤5：加载当前查询块
        # q: (BLOCK_M × D_HEAD) - 当前查询块数据
        q = tl.load(Q_block_ptr)
        q = q.to(tl.float32)                    # 转换为float32确保数值精度
        
        # ⚖️ 步骤6：应用注意力缩放因子
        # scale = 1/√d_head，用于缓解大维度下的梯度消失
        scale = 1.0 / tl.sqrt(D_HEAD.to(tl.float32))
        q = q * scale                           # q_scaled = q / √d_head
        
        # 🔄 步骤7：主循环 - 遍历K/V的所有块
        # 这是FlashAttention的核心：分块处理避免O(N²)内存使用
        for start_n in range(0, N, BLOCK_N):
            
            # 📥 步骤7.1：加载当前K/V块
            # k: (D_HEAD × BLOCK_N) - 当前键块（已转置）
            # v: (BLOCK_N × D_HEAD) - 当前值块
            k = tl.load(K_block_ptr)
            v = tl.load(V_block_ptr)
            k = k.to(tl.float32)                # 转换为float32确保数值精度
            v = v.to(tl.float32)
            
            # 🔢 步骤7.2：计算注意力分数 QK^T
            # q: (BLOCK_M × D_HEAD) @ k: (D_HEAD × BLOCK_N)
            # 结果形状: (BLOCK_M × BLOCK_N) - 当前查询块对当前键块的注意力分数
            qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            qk = tl.dot(q, k)                   # qk[i,j] = q[i] · k[j] (已缩放)
            
            # 🔒 步骤7.3：应用因果掩码（如果需要）
            # 在decoder自注意力中，位置i只能看到位置j≤i的信息
            if IS_CAUSAL:
                # 计算当前块的绝对位置索引
                offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)    # 查询位置: (BLOCK_M,)
                offs_n = start_n + tl.arange(0, BLOCK_N)              # 键位置: (BLOCK_N,)
                
                # 构建因果掩码: mask[i,j] = (位置i >= 位置j)
                # 形状: (BLOCK_M, BLOCK_N)
                mask = offs_m[:, None] >= offs_n[None, :]
                
                # 应用掩码：未来位置设为-∞，确保softmax后为0
                qk = tl.where(mask, qk, float("-inf"))
            
            # 📊 步骤7.4：在线softmax更新算法
            # 这是FlashAttention的核心创新：无需看到全部数据就能计算softmax
            
            # 计算当前块的最大值: m_ij = max(qk, dim=1)
            # m_ij: (BLOCK_M,) - 当前块每行的最大注意力分数
            m_ij = tl.max(qk, 1)
            
            # 更新全局最大值: m_i_new = max(m_i_old, m_ij)
            # m_i_new: (BLOCK_M,) - 包含当前块后的全局最大值
            m_i_new = tl.maximum(m_i, m_ij)
            
            # 计算重新缩放因子
            # alpha: 之前累加结果的缩放因子 = exp(m_old - m_new)
            # beta: 当前块的缩放因子 = exp(m_ij - m_new)
            alpha = tl.exp(m_i - m_i_new)         # 形状: (BLOCK_M,)
            beta = tl.exp(m_ij - m_i_new)         # 形状: (BLOCK_M,)
            
            # 更新指数和: l_i_new = alpha*l_i + beta*sum(exp(qk-m_new))
            # 这实现了在线的softmax分母更新
            l_i_new = alpha * l_i + beta * tl.sum(tl.exp(qk - m_i_new[:, None]), 1)
            # l_i_new: (BLOCK_M,) - 更新后的指数和
            
            # 🎯 步骤7.5：计算当前块的注意力权重
            # p_ij = exp(qk - m_new)，形状: (BLOCK_M × BLOCK_N)
            # 这是当前块的softmax权重（未归一化）
            p_ij = tl.exp(qk - m_i_new[:, None])
            
            # 🔄 步骤7.6：更新输出累加器
            # 首先重新缩放之前的累加结果
            acc_scale = l_i / l_i_new * alpha     # 形状: (BLOCK_M,)
            acc = acc * acc_scale[:, None]        # 重新缩放: (BLOCK_M × D_HEAD)
            
            # 然后添加当前块的贡献: p_ij @ v
            # p_ij: (BLOCK_M × BLOCK_N) @ v: (BLOCK_N × D_HEAD)
            # 结果: (BLOCK_M × D_HEAD)
            acc = acc + tl.dot(p_ij.to(v.dtype), v)
            
            # 📈 步骤7.7：更新运行时统计量
            l_i = l_i_new                         # 更新指数和
            m_i = m_i_new                         # 更新最大值
            
            # 🚀 步骤7.8：移动K/V块指针到下一块
            # K指针向右移动BLOCK_N列 (在转置视图中)
            K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
            # V指针向下移动BLOCK_N行
            V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        
        # ✅ 步骤8：最终归一化
        # 除以总的指数和，完成softmax计算
        # acc: (BLOCK_M × D_HEAD) / l_i: (BLOCK_M, 1)
        # 结果: (BLOCK_M × D_HEAD) - 最终的注意力输出
        acc = acc / l_i[:, None]
        
        # 💾 步骤9：存储输出结果
        # 将计算结果写回到输出张量的对应位置
        tl.store(O_block_ptr, acc.to(O.dtype.element_ty))
        
        # 📊 步骤10：存储log-sum-exp统计量
        # 计算LSE指针：定位到当前批次+头+查询块的位置
        L_ptr = L + off_b * stride_lb + off_h * stride_lh + start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        
        # 计算并存储LSE = m_i + log(l_i)
        # lse: (BLOCK_M,) - 用于反向传播的统计量
        lse = m_i + tl.log(l_i)
        tl.store(L_ptr, lse)


    class FlashAttentionTriton(Function):
        """
        FlashAttention 的 Triton GPU 内核实现
        
        使用自定义 CUDA 内核优化的版本，比 PyTorch 版本更高效。
        特别适用于长序列和大批次的场景。
        """
        
        @staticmethod
        def forward(ctx, q, k, v, is_causal=False):
            """
            🚀 使用 Triton GPU 内核的前向传播
            
            相比 PyTorch 版本的优势：
            1. 🏎️ 更好的内存局部性 - 减少全局内存访问
            2. ⚡ 减少内存带宽需求 - 片上计算更多
            3. 🎯 针对现代 GPU 架构优化 - 充分利用GPU并行能力
            
            输入形状：
            - q, k, v: (batch_size, seq_len, d_head)
            - is_causal: 布尔值
            
            输出形状：
            - output: (batch_size, seq_len, d_head)
            """
            # 📏 步骤1：获取张量形状信息
            batch_size, seq_len, d_head = q.shape
            
            # 🔧 步骤2：确保张量连续性和GPU放置
            # Triton内核要求连续的内存布局以获得最佳性能
            q = q.contiguous()          # 形状: (batch_size, seq_len, d_head)
            k = k.contiguous()          # 形状: (batch_size, seq_len, d_head)
            v = v.contiguous()          # 形状: (batch_size, seq_len, d_head)
            
            # 📦 步骤3：创建输出张量
            output = torch.empty_like(q)    # 形状: (batch_size, seq_len, d_head)
            # LSE统计量，用于反向传播和数值稳定性
            lse = torch.empty((batch_size, seq_len), device=q.device, dtype=torch.float32)
            
            # ⚙️ 步骤4：定义分块大小
            # 这些值平衡了内存使用和计算效率
            BLOCK_M = 64        # 查询块大小 (通常64)
            BLOCK_N = 64        # 键/值块大小 (通常64)
            BLOCK_K = d_head    # 头维度块大小 (等于完整头维度)
            
            # 🏗️ 步骤5：计算GPU网格维度
            # 每个GPU线程块处理一个查询块
            # grid = (查询块数量, 批次数, 头数)
            grid = (triton.cdiv(seq_len, BLOCK_M), batch_size, 1)
            
            # 🚀 步骤6：启动Triton内核
            # 传递所有必要的参数和内存布局信息
            flash_attention_forward_kernel[grid](
                # 输入输出张量
                q, k, v, output, lse,
                # Q张量的步长信息 (batch, head, seq, feat)
                q.stride(0), q.stride(1), q.stride(1), q.stride(2),
                # K张量的步长信息 (需要支持转置视图)
                k.stride(0), k.stride(1), k.stride(1), k.stride(2),
                # V张量的步长信息
                v.stride(0), v.stride(1), v.stride(1), v.stride(2),
                # 输出张量的步长信息
                output.stride(0), output.stride(1), output.stride(1), output.stride(2),
                # LSE张量的步长信息
                lse.stride(0), lse.stride(1), lse.stride(1),
                # 张量维度信息
                batch_size, 1, seq_len, seq_len, d_head,
                # 编译时常量
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=d_head,
                IS_CAUSAL=is_causal,
            )
            
            # 💾 步骤7：保存用于反向传播的张量
            # 保存形状：
            # q, k, v: (batch_size, seq_len, d_head)
            # output: (batch_size, seq_len, d_head) 
            # lse: (batch_size, seq_len)
            ctx.save_for_backward(q, k, v, output, lse)
            ctx.is_causal = is_causal
            
            # 返回最终输出，形状: (batch_size, seq_len, d_head)
            return output
        
        @staticmethod
        def backward(ctx, grad_output):
            """
            🔄 Triton FlashAttention 反向传播
            
            📝 注意：为了简化实现，这里回退到PyTorch版本
            在完整的生产实现中，反向传播也会使用自定义Triton内核
            
            输入形状：
            - grad_output: (batch_size, seq_len, d_head) - 来自上游的梯度
            
            输出形状：
            - 梯度元组：(∂L/∂Q, ∂L/∂K, ∂L/∂V, None)
            - 所有梯度形状都与对应输入相同
            """
            # 📦 步骤1：恢复保存的张量
            # q, k, v: (batch_size, seq_len, d_head) - 前向传播的输入
            # output: (batch_size, seq_len, d_head) - 前向传播的输出
            # lse: (batch_size, seq_len) - log-sum-exp统计量
            q, k, v, output, lse = ctx.saved_tensors
            is_causal = ctx.is_causal
            
            # 🔄 步骤2：准备梯度计算
            # 为了使用PyTorch自动微分，需要重新启用梯度跟踪
            # 在完整实现中，这里会使用自定义Triton反向传播内核
            q_temp = q.detach().requires_grad_(True)    # 形状: (batch_size, seq_len, d_head)
            k_temp = k.detach().requires_grad_(True)    # 形状: (batch_size, seq_len, d_head)
            v_temp = v.detach().requires_grad_(True)    # 形状: (batch_size, seq_len, d_head)
            
            # 🚀 步骤3：使用PyTorch版本重新计算前向传播
            # 这样可以利用PyTorch的自动微分来计算梯度
            # 产业级实现会使用专门的Triton反向内核以获得更好性能
            output_temp = FlashAttentionPyTorch.apply(q_temp, k_temp, v_temp, is_causal)
            
            # 📊 步骤4：计算梯度
            # grad_output: (batch_size, seq_len, d_head) - 上游梯度
            torch.autograd.backward(output_temp, grad_output)
            
            # 📤 步骤5：返回计算得到的梯度
            # 梯度形状都与对应输入张量相同：
            # q_temp.grad: (batch_size, seq_len, d_head) - ∂L/∂Q
            # k_temp.grad: (batch_size, seq_len, d_head) - ∂L/∂K  
            # v_temp.grad: (batch_size, seq_len, d_head) - ∂L/∂V
            # None: is_causal不需要梯度
            return q_temp.grad, k_temp.grad, v_temp.grad, None

else:
    # Triton 不可用时的后备实现
    class FlashAttentionTriton(Function):
        @staticmethod
        def forward(ctx, q, k, v, is_causal=False):
            raise RuntimeError("Triton 不可用。无法使用 FlashAttentionTriton。请在支持 CUDA 的环境中运行。")
        
        @staticmethod  
        def backward(ctx, grad_output):
            raise RuntimeError("Triton 不可用。无法使用 FlashAttentionTriton。请在支持 CUDA 的环境中运行。")
