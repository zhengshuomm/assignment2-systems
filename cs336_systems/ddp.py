"""
🔥 分布式数据并行 (DDP) 实现 - CS336 作业2

本模块提供两种DDP实现策略：
1. DDPIndividualParameters: 逐个参数同步 - 通信与计算重叠优化
2. DDPBucketed: 分桶参数同步 - 批量通信减少开销

核心概念：
- 数据并行：每个GPU处理不同的数据批次
- 梯度同步：训练后所有GPU的梯度必须保持一致  
- 异步通信：梯度就绪时立即开始同步，无需等待所有参数
- 参数广播：确保所有GPU从相同的初始状态开始
"""

import torch
import torch.distributed as dist
import torch.nn as nn
from typing import List, Dict, Optional, Any
import threading
import time
from collections import defaultdict


def _get_param_size_mb(param: torch.nn.Parameter) -> float:
    """
    📏 计算参数大小（以MB为单位）
    
    用于分桶策略中的参数分组决策
    
    Args:
        param: PyTorch参数张量
        
    Returns:
        float: 参数大小（MB）
        
    计算公式：参数数量 × 每个元素字节数 ÷ (1024²)
    """
    return param.numel() * param.element_size() / (1024 * 1024)


class DDPIndividualParameters(nn.Module):
    """
    🔄 逐个参数同步的DDP实现
    
    核心策略：
    - 每个参数梯度就绪时立即开始同步
    - 通信与计算重叠，提高训练效率
    - 适用于参数大小差异较大的模型
    
    工作流程：
    1. 注册反向传播钩子到每个参数
    2. 梯度计算完成时触发异步all-reduce
    3. 在优化器步骤前等待所有同步完成
    4. 梯度平均后更新参数
    
    优势：
    - 最大化通信与计算重叠
    - 减少GPU空闲时间
    - 对不同大小参数都有良好表现
    """
    
    def __init__(self, module: nn.Module):
        """
        🏗️ 初始化逐个参数同步DDP
        
        Args:
            module: 要包装的PyTorch模型
        """
        super().__init__()
        
        # 🎯 步骤1：保存基本信息
        self.module = module                          # 被包装的原始模型
        self.world_size = dist.get_world_size()       # 总GPU数量
        self.rank = dist.get_rank()                   # 当前GPU编号
        
        # 📋 步骤2：建立参数追踪数据结构
        self.parameters_list = list(module.parameters())  # 所有参数列表
        # 参数到名称的映射，用于调试和日志
        self.param_to_name = {param: name for name, param in module.named_parameters()}
        self.param_hooks = {}                         # 参数钩子句柄映射
        self.pending_grads = set()                    # 待同步的参数集合
        self.sync_handles = {}                        # 异步通信句柄映射
        
        # 🔄 步骤3：广播初始参数确保一致性
        # 所有GPU必须从相同的初始参数开始训练
        self._broadcast_parameters()
        
        # 🪝 步骤4：注册梯度同步钩子
        # 每个参数梯度计算完成时自动触发同步
        self._register_hooks()
    
    def _broadcast_parameters(self):
        """
        📡 广播参数：从rank 0同步到所有其他rank
        
        确保所有GPU从完全相同的初始参数开始训练，
        这对分布式训练的一致性至关重要。
        """
        with torch.no_grad():  # 禁用梯度计算，这是初始化操作
            for param in self.parameters_list:
                # 📤 广播所有参数（不仅仅是requires_grad=True的）
                # 这确保了所有rank的完全一致性，包括批归一化等参数
                dist.broadcast(param.data, src=0)  # 从rank 0广播到所有rank
    
    def _register_hooks(self):
        """
        🪝 注册反向传播钩子进行梯度同步
        
        为每个需要梯度的参数注册钩子函数，
        当该参数的梯度计算完成时自动触发同步。
        """
        for param in self.parameters_list:
            if param.requires_grad:  # 只为需要梯度的参数注册钩子
                # 创建并注册钩子，返回句柄用于后续管理
                handle = param.register_hook(self._make_hook(param))
                self.param_hooks[param] = handle  # 保存句柄以便清理
    
    def _make_hook(self, param: torch.nn.Parameter):
        """
        🎣 创建特定参数的钩子函数
        
        Args:
            param: 目标参数
            
        Returns:
            hook函数，在参数梯度计算完成时被调用
            
        钩子机制：PyTorch在计算完该参数的梯度后自动调用此函数
        """
        def hook(grad):
            """
            梯度钩子函数
            
            Args:
                grad: 刚计算完成的梯度张量
                
            Returns:
                原始梯度（钩子不修改梯度值）
            """
            if grad is not None:
                # 🚀 启动该参数梯度的异步all-reduce同步
                # 这实现了通信与计算的重叠
                self._start_grad_sync(param, grad)
            return grad  # 返回原始梯度，不做修改
        return hook
    
    def _start_grad_sync(self, param: torch.nn.Parameter, grad: torch.Tensor):
        """
        🚀 启动参数的异步梯度同步
        
        Args:
            param: 需要同步的参数
            grad: 该参数的梯度张量
            
        异步通信策略：
        1. 避免重复同步同一参数
        2. 复制梯度避免竞态条件
        3. 启动异步all-reduce操作
        4. 保存通信句柄用于后续等待
        """
        if param not in self.pending_grads:  # 避免重复同步
            self.pending_grads.add(param)    # 标记为待同步
            
            # 🔄 创建梯度副本用于all-reduce
            # 避免竞态条件：原梯度可能在通信过程中被修改
            grad_copy = grad.clone()
            
            # 🌐 启动异步all-reduce求和所有rank的梯度
            # async_op=True: 非阻塞操作，允许通信与计算重叠
            handle = dist.all_reduce(grad_copy, op=dist.ReduceOp.SUM, async_op=True)
            
            # 💾 保存通信句柄和梯度副本，用于后续等待和复制
            self.sync_handles[param] = (handle, grad_copy)
    
    def finish_gradient_synchronization(self):
        """
        ⏳ 等待所有梯度同步完成
        
        在优化器步骤前调用，确保所有参数的梯度已同步。
        
        处理流程：
        1. 等待所有异步通信完成
        2. 计算梯度平均值 (sum / world_size)
        3. 复制同步后的梯度回原参数
        4. 清理临时数据结构
        """
        # 🔄 遍历所有待同步的参数
        for param in list(self.pending_grads):
            if param in self.sync_handles:
                # 📥 获取通信句柄和梯度副本
                handle, grad_copy = self.sync_handles[param]
                
                # ⏳ 等待all-reduce操作完成
                handle.wait()
                
                # ➗ 计算梯度平均值：sum → avg
                # all-reduce得到的是所有rank的梯度和，需要除以rank数得到平均值
                grad_copy.div_(self.world_size)
                
                # 📋 将同步后的梯度复制回原参数
                param.grad.copy_(grad_copy)
                
                # 🧹 清理通信句柄
                del self.sync_handles[param]
            
            # 🗑️ 从待同步集合中移除
            self.pending_grads.remove(param)
    
    def forward(self, *args, **kwargs):
        """
        🔀 前向传播：通过包装的模型
        
        Args:
            *args, **kwargs: 传递给原始模型的参数
            
        Returns:
            模型前向传播的输出
            
        注意：这里只是简单转发，真正的DDP魔法在反向传播的钩子中
        """
        return self.module(*args, **kwargs)


class DDPBucketed(nn.Module):
    """
    🪣 分桶同步的DDP实现
    
    核心策略：
    - 将多个小参数打包成桶进行批量同步
    - 减少通信次数，提高带宽利用率
    - 适用于有大量小参数的模型
    
    工作流程：
    1. 按大小将参数分组到不同的桶中
    2. 当桶内所有参数梯度就绪时启动同步
    3. 扁平化桶内梯度，进行批量all-reduce
    4. 同步后重新分割回各个参数
    
    优势：
    - 减少通信延迟影响
    - 提高网络带宽利用率
    - 对小参数密集的模型更高效
    """
    
    def __init__(self, module: nn.Module, bucket_size_mb: float):
        """
        🏗️ 初始化分桶DDP
        
        Args:
            module: 要包装的PyTorch模型
            bucket_size_mb: 桶大小限制（MB），控制批量通信的粒度
        """
        super().__init__()
        
        # 🎯 步骤1：保存基本信息
        self.module = module                          # 被包装的原始模型
        self.world_size = dist.get_world_size()       # 总GPU数量
        self.rank = dist.get_rank()                   # 当前GPU编号
        self.bucket_size_mb = bucket_size_mb          # 桶大小限制(MB)
        
        # 📋 步骤2：建立参数追踪
        self.parameters_list = list(module.parameters())  # 所有参数列表
        # 参数名称映射，用于调试
        self.param_to_name = {param: name for name, param in module.named_parameters()}
        
        # 🪣 步骤3：创建参数桶
        self.buckets = self._create_buckets()         # 按大小分组参数
        self.param_to_bucket = {}                     # 参数到桶ID的映射
        for bucket_id, bucket in enumerate(self.buckets):
            for param in bucket['params']:
                self.param_to_bucket[param] = bucket_id
        
        # 📊 步骤4：初始化同步状态追踪
        self.bucket_ready_counts = [0] * len(self.buckets)  # 每个桶的就绪参数计数
        self.bucket_sync_handles = {}                 # 桶级别的通信句柄
        self.bucket_grads = {}                        # 桶内参数梯度缓存
        self.param_hooks = {}                         # 参数钩子句柄
        
        # 🔄 步骤5：广播初始参数确保一致性
        self._broadcast_parameters()
        
        # 🪝 步骤6：注册梯度同步钩子
        self._register_hooks()
    
    def _create_buckets(self) -> List[Dict[str, Any]]:
        """
        🪣 创建参数桶：基于大小限制的智能分组
        
        分桶策略：
        1. 按参数大小降序排列（大参数优先）
        2. 贪心装填：不超过size_mb限制
        3. 避免空桶和过小桶
        
        Returns:
            List[Dict]: 桶列表，每个桶包含{'params': [...], 'size_mb': float}
        """
        buckets = []
        current_bucket = {'params': [], 'size_mb': 0.0}
        
        # 📏 按参数大小排序（大到小）实现更好的桶装填效率
        # 只考虑需要梯度的参数，因为只有它们需要同步
        params_with_size = [(param, _get_param_size_mb(param)) 
                           for param in self.parameters_list if param.requires_grad]
        params_with_size.sort(key=lambda x: x[1], reverse=True)  # 降序排列
        
        # 🎯 贪心算法装填桶
        for param, size_mb in params_with_size:
            # 💡 判断是否需要新桶：
            # 1. 添加当前参数会超过桶大小限制
            # 2. 当前桶不为空（避免单个大参数无法装填的死锁）
            if (current_bucket['size_mb'] + size_mb > self.bucket_size_mb and 
                len(current_bucket['params']) > 0):
                # 📦 封装当前桶并开始新桶
                buckets.append(current_bucket)
                current_bucket = {'params': [], 'size_mb': 0.0}
            
            # ➕ 将参数添加到当前桶
            current_bucket['params'].append(param)
            current_bucket['size_mb'] += size_mb
        
        # 📦 添加最后一个桶（如果非空）
        if len(current_bucket['params']) > 0:
            buckets.append(current_bucket)
        
        return buckets
    
    def _broadcast_parameters(self):
        """
        📡 广播参数：从rank 0同步到所有其他rank
        
        确保所有GPU从完全相同的初始参数开始训练，
        这对分布式训练的一致性至关重要。
        """
        with torch.no_grad():  # 禁用梯度计算，这是初始化操作
            for param in self.parameters_list:
                # 📤 广播所有参数（不仅仅是requires_grad=True的）
                # 这确保了所有rank的完全一致性，包括批归一化等参数
                dist.broadcast(param.data, src=0)  # 从rank 0广播到所有rank
    
    def _register_hooks(self):
        """
        🪝 注册反向传播钩子进行梯度同步
        
        为每个需要梯度的参数注册钩子函数，
        当该参数的梯度计算完成时自动触发桶级别的同步逻辑。
        """
        for param in self.parameters_list:
            if param.requires_grad:  # 只为需要梯度的参数注册钩子
                # 创建并注册钩子，返回句柄用于后续管理
                handle = param.register_hook(self._make_hook(param))
                self.param_hooks[param] = handle  # 保存句柄以便清理
    
    def _make_hook(self, param: torch.nn.Parameter):
        """
        🎣 创建特定参数的钩子函数
        
        Args:
            param: 目标参数
            
        Returns:
            hook函数，在参数梯度计算完成时被调用
            
        桶钩子机制：PyTorch在计算完该参数的梯度后自动调用，
        触发桶级别的梯度收集和同步逻辑。
        """
        def hook(grad):
            """
            桶梯度钩子函数
            
            Args:
                grad: 刚计算完成的梯度张量
                
            Returns:
                原始梯度（钩子不修改梯度值）
            """
            if grad is not None:
                # 🪣 处理参数梯度就绪，触发桶级别同步逻辑
                self._handle_grad_ready(param, grad)
            return grad  # 返回原始梯度，不做修改
        return hook
    
    def _handle_grad_ready(self, param: torch.nn.Parameter, grad: torch.Tensor):
        """
        📥 处理参数梯度就绪事件
        
        Args:
            param: 梯度就绪的参数
            grad: 该参数的梯度张量
            
        桶同步策略：
        1. 收集桶内参数的梯度
        2. 计数已就绪的参数
        3. 当桶内所有参数就绪时启动同步
        """
        # 🔍 查找参数所属的桶
        bucket_id = self.param_to_bucket[param]
        bucket = self.buckets[bucket_id]
        
        # 💾 存储梯度到桶缓存
        if bucket_id not in self.bucket_grads:
            self.bucket_grads[bucket_id] = {}  # 初始化桶梯度字典
        self.bucket_grads[bucket_id][param] = grad  # 缓存当前参数梯度
        
        # 📊 增加该桶的就绪参数计数
        self.bucket_ready_counts[bucket_id] += 1
        
        # 🚀 检查桶是否完全就绪：所有参数梯度都已计算完成
        if self.bucket_ready_counts[bucket_id] == len(bucket['params']):
            # 💡 桶就绪！启动批量同步
            self._start_bucket_sync(bucket_id)
    
    def _start_bucket_sync(self, bucket_id: int):
        """
        🚀 启动桶的批量同步
        
        Args:
            bucket_id: 要同步的桶ID
            
        批量同步策略：
        1. 扁平化桶内所有梯度为连续张量
        2. 进行单次批量all-reduce通信
        3. 保存通信句柄用于后续等待
        
        优势：减少通信次数，提高带宽利用率
        """
        bucket = self.buckets[bucket_id]
        
        # 📏 扁平化桶内所有梯度
        # 将不同形状的参数梯度展平为1D张量便于拼接
        grad_list = []
        for param in bucket['params']:
            grad = self.bucket_grads[bucket_id][param]
            grad_list.append(grad.flatten())  # 展平为1D张量
        
        # 🔗 拼接所有梯度为单个连续张量
        if grad_list:
            bucket_grad = torch.cat(grad_list)  # 连接所有扁平化梯度
            
            # 🔄 创建副本用于all-reduce，避免竞态条件
            # 原梯度可能在通信过程中被修改
            bucket_grad_copy = bucket_grad.clone()
            
            # 🌐 启动异步all-reduce：批量同步整个桶
            # 单次通信处理多个参数，显著减少通信开销
            handle = dist.all_reduce(bucket_grad_copy, op=dist.ReduceOp.SUM, async_op=True)
            
            # 💾 保存通信句柄、同步后梯度和原始梯度列表
            # 用于后续等待、平均和重新分割
            self.bucket_sync_handles[bucket_id] = (handle, bucket_grad_copy, grad_list)
    
    def finish_gradient_synchronization(self):
        """
        ⏳ 完成所有桶的梯度同步
        
        在优化器步骤前调用，确保所有桶的梯度已同步完成。
        
        处理流程：
        1. 等待所有桶的异步通信完成
        2. 计算梯度平均值 (sum / world_size)
        3. 重新分割并复制梯度回各个参数
        4. 清理临时数据并重置状态
        """
        # 🔄 遍历所有桶，等待同步完成
        for bucket_id in range(len(self.buckets)):
            if bucket_id in self.bucket_sync_handles:
                # 📥 获取桶的通信句柄和梯度数据
                handle, bucket_grad, original_grad_list = self.bucket_sync_handles[bucket_id]
                
                # ⏳ 等待桶的all-reduce操作完成
                handle.wait()
                
                # ➗ 计算梯度平均值：sum → avg
                # all-reduce得到的是所有rank的梯度和，需要除以rank数得到平均值
                bucket_grad.div_(self.world_size)
                
                # 📋 将同步后的梯度重新分割并复制回各个参数
                self._copy_bucket_grads_back(bucket_id, bucket_grad, original_grad_list)
                
                # 🧹 清理通信句柄
                del self.bucket_sync_handles[bucket_id]
        
        # 🔄 重置状态准备下一次迭代
        self.bucket_ready_counts = [0] * len(self.buckets)  # 重置就绪计数
        self.bucket_grads = {}  # 清空梯度缓存
    
    def _copy_bucket_grads_back(self, bucket_id: int, bucket_grad: torch.Tensor, 
                               original_grad_list: List[torch.Tensor]):
        """
        📋 将同步后的桶梯度重新分割回各个参数
        
        Args:
            bucket_id: 桶ID
            bucket_grad: 同步后的扁平化桶梯度张量
            original_grad_list: 原始梯度列表（用于确定分割大小）
            
        分割策略：
        1. 按原始梯度大小顺序分割扁平化张量
        2. 重新塑形为原参数梯度的形状
        3. 复制回参数的grad属性
        """
        bucket = self.buckets[bucket_id]
        
        # ✂️ 按原始大小重新分割拼接的梯度
        offset = 0  # 当前分割位置偏移量
        for i, param in enumerate(bucket['params']):
            # 📏 获取原始梯度的元素数量
            grad_size = original_grad_list[i].numel()
            
            # ✂️ 从扁平化梯度中切片出当前参数的部分
            param_grad = bucket_grad[offset:offset + grad_size]
            
            # 🔄 重新塑形为原参数梯度的形状
            param_grad = param_grad.view_as(param.grad)
            
            # 📋 复制同步后的梯度到参数
            param.grad.copy_(param_grad)
            
            # ➡️ 更新偏移量到下一个参数
            offset += grad_size
    
    def start_bucket_preparation(self):
        """
        🔧 开始桶准备：在每个训练步骤开始时调用
        
        重置桶状态以准备新一轮的梯度收集和同步。
        确保上一次训练步骤的状态不会影响当前步骤。
        """
        # 🔄 重置桶状态
        self.bucket_ready_counts = [0] * len(self.buckets)  # 重置就绪计数
        self.bucket_grads = {}  # 清空梯度缓存
        # 🧹 清理任何待处理的同步句柄
        self.bucket_sync_handles = {}
    
    def forward(self, *args, **kwargs):
        """
        🔀 前向传播：通过包装的模型
        
        Args:
            *args, **kwargs: 传递给原始模型的参数
            
        Returns:
            模型前向传播的输出
            
        注意：这里只是简单转发，真正的DDP魔法在反向传播的桶钩子中
        """
        return self.module(*args, **kwargs)
