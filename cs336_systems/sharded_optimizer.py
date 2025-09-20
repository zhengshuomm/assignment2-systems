"""
🔀 分片优化器实现 - CS336 作业2

本模块实现了跨多个进程的优化器状态分片，
用于在分布式训练中减少内存使用。

核心概念：
- 状态分片：每个GPU只维护部分参数的优化器状态
- 内存优化：显著减少单GPU的内存占用
- 协调更新：通过通信确保参数更新的一致性
- 梯度同步：所有GPU共享相同的梯度信息

优势：
- 🚀 大幅减少GPU内存使用
- ⚡ 支持更大模型的分布式训练
- 🔄 保持训练结果的一致性
"""

import torch
import torch.distributed as dist
from torch.optim import Optimizer
from typing import Dict, List, Any, Iterator, Optional, Union
import logging

logger = logging.getLogger(__name__)


class ShardedOptimizer:
    """
    🔀 分片优化器：跨多个进程分片优化器状态的包装器
    
    核心策略：
    - 每个进程只维护部分参数的优化器状态
    - 减少单进程内存使用量
    - 通过协调的方式进行参数更新
    
    工作流程：
    1. 参数分片：将模型参数分配给不同的GPU
    2. 梯度收集：收集所有GPU的梯度信息
    3. 协调更新：每个GPU更新其负责的参数
    4. 参数广播：同步更新后的参数到所有GPU
    
    内存优势：
    - 优化器状态内存使用量 ÷ GPU数量
    - 支持训练更大的模型
    - 保持计算精度和训练稳定性
    """
    
    def __init__(self, params, optimizer_cls, **kwargs):
        """
        🏗️ 初始化分片优化器
        
        Args:
            params: 参数迭代器或参数组列表
            optimizer_cls: 要包装的优化器类 (例如 torch.optim.AdamW)
            **kwargs: 传递给优化器构造函数的关键字参数
        """
        # 🔄 步骤1：参数预处理
        # 将生成器转换为列表以便多次遍历
        if hasattr(params, '__iter__') and not isinstance(params, list):
            params = list(params)
        
        # 💾 保存优化器配置
        self.optimizer_cls = optimizer_cls          # 优化器类（如AdamW）
        self.optimizer_kwargs = kwargs              # 优化器参数（学习率等）
        
        # 🌐 步骤2：获取分布式训练信息
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1  # 总GPU数量
        self.rank = dist.get_rank() if dist.is_initialized() else 0              # 当前GPU编号
        
        # 📋 步骤3：处理参数组
        # 支持两种输入格式：参数列表 或 参数组字典列表
        if isinstance(params[0], dict):
            self.param_groups = params              # 已经是参数组格式
        else:
            self.param_groups = [{'params': params}]  # 包装成参数组格式
        
        # 🔧 为参数组添加默认值（学习率、权重衰减等）
        for group in self.param_groups:
            for key, value in kwargs.items():
                group.setdefault(key, value)        # 如果没有设置则使用默认值
        
        # 📏 步骤4：扁平化所有参数
        # 从嵌套的参数组中提取所有参数到一个列表
        self.all_params = []
        for group in self.param_groups:
            self.all_params.extend(group['params'])
        
        # 🔀 步骤5：执行参数分片
        # 这是分片优化器的核心：将参数分配给不同的GPU
        self.local_params, self.param_to_rank, self.rank_to_params = self._shard_parameters()
        
        # 🆔 创建参数ID集合用于高效查找
        # 使用id()而不是直接比较张量，避免形状不匹配的错误
        self.local_param_ids = {id(p) for p in self.local_params}
        
        # 🎯 步骤6：创建真正的分片优化器
        # 每个rank只创建其负责参数的优化器，实现真正的内存节省
        local_params = []
        for param_name, param in self.rank_to_params[self.rank]:
            local_params.append(param)
        
        if local_params:
            # 只为当前rank负责的参数创建优化器
            self.local_optimizer = optimizer_cls(local_params, **kwargs)
        else:
            # 如果当前rank没有负责的参数，创建一个空的优化器状态
            self.local_optimizer = None
        
        
        # 🔄 步骤7：确保所有rank的参数初始状态一致
        # 同步所有参数以确保初始状态完全相同
        self._broadcast_parameters(grad_params_only=False)
        
        # 📊 步骤8：记录分片信息
        logger.info(f"Rank {self.rank}: Managing {len(self.local_params)} out of {len(self.all_params)} parameters")
    
    def _shard_parameters(self):
        """
        🔀 分片参数：基于参数索引将参数分配给不同rank
        
        分片策略：Round-Robin分配
        - 参数0 → rank 0
        - 参数1 → rank 1  
        - 参数2 → rank 2
        - 参数3 → rank 0 (循环)
        
        Returns:
            tuple: (本地参数列表, 参数到rank映射, rank到参数映射)
        """
        local_params = []                    # 当前rank负责的参数
        param_to_rank = {}                   # 参数 → rank 映射
        rank_to_params = {rank: [] for rank in range(self.world_size)}  # rank → 参数列表映射
        
        # 🔄 遍历所有参数，使用轮询方式分配
        for i, param in enumerate(self.all_params):
            # 🎯 轮询分配：确保负载均衡
            assigned_rank = i % self.world_size
            
            # 📋 建立映射关系
            param_to_rank[param] = assigned_rank
            rank_to_params[assigned_rank].append((i, param))  # 保存(索引, 参数)元组
            
            # 📥 如果分配给当前rank，加入本地参数列表
            if assigned_rank == self.rank:
                local_params.append(param)
        
        return local_params, param_to_rank, rank_to_params
    
    def zero_grad(self, set_to_none: bool = False):
        """
        🧹 清零所有参数的梯度
        
        Args:
            set_to_none: 如果为True，将梯度设为None而不是零张量
                        （可以节省内存）
        """
        for param in self.all_params:
            if set_to_none:
                param.grad = None           # 内存高效：释放梯度张量
            elif param.grad is not None:
                param.grad.zero_()          # 传统方式：将梯度置零
    
    def step(self, closure=None):
        """
        🚀 执行真正的分片优化步骤
        
        分片优化器的完整流程（确保数学等价性）：
        1. 同步所有参数的梯度到所有rank
        2. 每个rank更新其负责的参数
        3. 广播更新后的参数到所有rank
        
        这种方法确保与非分片优化器的数学等价性。
        
        Args:
            closure: 可选的闭包函数，用于重新计算损失
            
        Returns:
            loss: 如果提供了closure，返回损失值
        """
        loss = None
        if closure is not None:
            loss = closure()  # 重新计算损失（用于某些优化器）
        
        # 🔄 步骤1：确保所有rank有相同的梯度
        # 这是关键：所有rank必须有相同的梯度才能保证一致性
        self._sync_all_gradients()
        
        # 🔧 步骤2：只有负责的rank更新其参数
        # 这实现了真正的分片：每个rank只处理部分参数
        if self.local_optimizer is not None:
            self.local_optimizer.step()
        
        # 📤 步骤3：广播更新后的参数到所有rank
        # 确保所有rank都有最新的参数值
        self._broadcast_parameters(grad_params_only=True)
        
        return loss
    
    def _sync_all_gradients(self):
        """
        🌐 同步所有rank的梯度
        
        确保所有GPU有相同的梯度信息，这是分布式训练一致性的关键。
        
        同步策略：
        1. 对每个参数执行all-reduce求和
        2. 除以world_size得到平均梯度
        3. 所有rank获得相同的平均梯度
        """
        if not dist.is_initialized():
            return  # 非分布式环境，无需同步
            
        # 🔄 对所有参数的梯度进行平均
        for param in self.all_params:
            if param.grad is not None:
                # 📡 all-reduce求和：收集所有rank的梯度
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                # ➗ 计算平均值：sum / world_size
                param.grad.div_(self.world_size)
    
    def _broadcast_parameters(self, grad_params_only=False):
        """
        📤 广播更新后的参数：从每个rank到所有其他rank
        
        这是分片优化器的参数同步阶段：
        - 每个rank广播其"拥有"并更新后的参数
        - 所有rank接收并更新这些参数
        - 确保所有rank有完全相同的模型参数
        
        Args:
            grad_params_only: 如果为True，只广播需要梯度的参数
                             这在初始化时很有用，避免干扰no_grad参数
        
        工作流程：
        1. 遍历每个rank
        2. 该rank广播其负责的参数
        3. 所有rank（包括发送方）更新这些参数
        """
        if not dist.is_initialized():
            return  # 非分布式环境，无需广播
        
        # 🔄 每个rank轮流广播其更新后的参数
        for rank in range(self.world_size):
            # 📋 获取该rank负责的参数
            rank_params = [param for _, param in self.rank_to_params[rank]]
            if not rank_params:
                continue  # 该rank无负责的参数，跳过
            
            # 🔍 如果只处理需要梯度的参数，进行过滤
            if grad_params_only:
                rank_params = [p for p in rank_params if p.requires_grad]
            
            if not rank_params:
                continue  # 过滤后没有参数，跳过
            
            # 📏 扁平化参数数据
            param_list = [param.data.flatten() for param in rank_params]
            if param_list:
                # 🔗 拼接所有参数为单个张量
                flattened_params = torch.cat(param_list)
                
                # 📡 从拥有rank广播参数到所有rank
                # src=rank: 指定哪个rank是数据源
                dist.broadcast(flattened_params, src=rank)
                
                # 📋 将参数复制回去（拥有和非拥有rank都需要这个操作）
                # 这确保所有rank都有最新的参数值
                offset = 0
                for param in rank_params:
                    param_size = param.numel()
                    # ✂️ 从扁平化参数中切片并复制到参数
                    param.data.copy_(
                        flattened_params[offset:offset + param_size].view_as(param)
                    )
                    offset += param_size
    
    def state_dict(self):
        """
        📋 返回分片优化器的状态字典
        
        真正分片实现中，只返回当前rank负责的状态。
        在分布式训练中，各rank的状态会分别保存。
        
        Returns:
            dict: 包含当前rank优化器状态的字典
        """
        if self.local_optimizer is not None:
            return self.local_optimizer.state_dict()
        return {'state': {}, 'param_groups': []}
    
    def load_state_dict(self, state_dict):
        """
        📥 加载分片优化器状态字典
        
        Args:
            state_dict: 要加载的状态字典
        """
        if self.local_optimizer is not None:
            self.local_optimizer.load_state_dict(state_dict)



def get_sharded_optimizer(params, optimizer_cls, **kwargs):
    """
    🏭 创建分片优化器的工厂函数
    
    Args:
        params: 参数迭代器或参数组列表
        optimizer_cls: 要包装的优化器类
        **kwargs: 优化器的关键字参数
        
    Returns:
        ShardedOptimizer: 分片优化器实例
        
    使用示例：
        sharded_opt = get_sharded_optimizer(
            model.parameters(), 
            torch.optim.AdamW, 
            lr=1e-3, 
            weight_decay=0.01
        )
    """
    return ShardedOptimizer(params, optimizer_cls, **kwargs)
