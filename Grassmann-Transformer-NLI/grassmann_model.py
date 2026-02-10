# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 17:11:16 2026

@author: Meimei.Huang
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional, Tuple
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertModel
import itertools
from tqdm import tqdm
class PluckerEmbedding(nn.Module):
    """计算Plücker坐标：将一对向量嵌入到Grassmann流形Gr(2, r)"""
    def __init__(self, r: int):
        super().__init__()
        self.r = r
        # Plücker坐标的维度是C(r, 2) = r*(r-1)/2
        self.output_dim = r * (r - 1) // 2
        # 预计算所有i<j的索引对
        self.register_buffer('i_indices', None)
        self.register_buffer('j_indices', None)
    def _setup_indices(self, device):
        """设置索引对，如果尚未设置"""
        if self.i_indices is None or self.i_indices.device != device:
            indices = list(itertools.combinations(range(self.r), 2))
            indices = torch.tensor(indices, device=device)
            self.i_indices = indices[:, 0] # [output_dim]
            self.j_indices = indices[:, 1] # [output_dim]
    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        参数:
            u: [batch, seq_len, r] 或 [batch, r]
            v: [batch, seq_len, r] 或 [batch, r]
        返回:
            p: [batch, seq_len, output_dim] 或 [batch, output_dim] - Plücker坐标
        """
        batch_shape = u.shape[:-1]
        r = u.shape[-1]
        # 确保索引已设置
        self._setup_indices(u.device)
        # 获取索引
        i_indices = self.i_indices
        j_indices = self.j_indices
        output_dim = len(i_indices)
        # 重塑输入以便广播
        u_reshaped = u.contiguous()
        v_reshaped = v.contiguous()
        # 方法1: 使用高级索引 (更高效)
        # 收集u_i, u_j, v_i, v_j
        u_i = u_reshaped[..., i_indices] # [..., output_dim]
        u_j = u_reshaped[..., j_indices] # [..., output_dim]
        v_i = v_reshaped[..., i_indices] # [..., output_dim]
        v_j = v_reshaped[..., j_indices] # [..., output_dim]
        # 计算Plücker坐标: p_ij = u_i*v_j - u_j*v_i
        p = u_i * v_j - u_j * v_i # [..., output_dim]
        return p
class CausalGrassmannMixing(nn.Module):
    """因果Grassmann混合层 - 替代自注意力机制的核心模块"""
    def __init__(self, d_model: int = 256, r: int = 32, windows: List[int] = None, 
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.r = r # 降维后的维度
        self.n_heads = n_heads
        self.windows = windows or [1, 2, 4, 8, 12, 16] # 论文中的多尺度窗口
        # 线性降维层
        self.reduce = nn.Linear(d_model, r * n_heads, bias=False)
        # Plücker嵌入
        self.plucker = PluckerEmbedding(r)
        plucker_dim = self.plucker.output_dim
        # 将Plücker坐标投影回模型维度
        self.proj = nn.Linear(plucker_dim * n_heads * len(windows), d_model)
        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        # 层归一化
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [batch, seq_len, d_model] - 输入序列
        返回:
            out: [batch, seq_len, d_model] - 输出序列
        """
        batch_size, seq_len, _ = x.shape
        residual = x
        # 1. 线性降维
        z = self.reduce(x) # [batch, seq_len, r*n_heads]
        z = z.view(batch_size, seq_len, self.n_heads, self.r)
        z = z.permute(0, 2, 1, 3) # [batch, n_heads, seq_len, r]
        # 2. 多尺度窗口的因果Grassmann混合
        plucker_features = []
        for head_idx in range(self.n_heads):
            z_head = z[:, head_idx, :, :] # [batch, seq_len, r]
            for delta in self.windows:
                # 因果配对：每个位置t与t+delta配对
                if delta > 0 and delta < seq_len:
                    # 创建偏移对
                    z_t = z_head[:, :-delta, :] # [batch, seq_len-delta, r]
                    z_t_delta = z_head[:, delta:, :] # [batch, seq_len-delta, r]
                    # 确保序列长度匹配
                    min_len = min(z_t.size(1), z_t_delta.size(1))
                    z_t = z_t[:, :min_len, :]
                    z_t_delta = z_t_delta[:, :min_len, :]
                    # 计算Plücker坐标
                    p = self.plucker(z_t, z_t_delta) # [batch, min_len, plucker_dim]
                    # 填充回原始序列长度
                    pad_right = seq_len - min_len
                    pad_left = delta
                    p_padded = torch.zeros(batch_size, seq_len, p.size(-1), device=p.device)
                    p_padded[:, pad_left:pad_left+min_len, :] = p
                    plucker_features.append(p_padded)
                else:
                    # 如果delta无效，使用零特征
                    p = torch.zeros(batch_size, seq_len, self.plucker.output_dim, device=z_head.device)
                    plucker_features.append(p)
        # 3. 聚合所有窗口和头部的特征
        if plucker_features:
            features = torch.cat(plucker_features, dim=-1) # [batch, seq_len, n_heads*windows*plucker_dim]
        else:
            # 如果没有有效的配对，使用零特征
            total_dim = self.n_heads * len(self.windows) * self.plucker.output_dim
            features = torch.zeros(batch_size, seq_len, total_dim, device=x.device)
        # 4. 投影回模型维度
        g = self.proj(features) # [batch, seq_len, d_model]
        # 5. 门控融合
        gate = self.gate(x)
        out = gate * g + (1 - gate) * x
        # 6. 层归一化和残差连接
        out = self.norm(out)
        out = residual + self.dropout(out)
        return out
class FeedForward(nn.Module):
    """前馈网络模块"""
    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.gelu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.norm(x)
        return residual + self.dropout(x)
class GrassmannBlock(nn.Module):
    """完整的Grassmann块 - 替代Transformer块"""
    def __init__(self, d_model: int = 256, r: int = 32, d_ff: int = 1024,
                 windows: List[int] = None, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.grassmann_mixing = CausalGrassmannMixing(
            d_model=d_model, r=r, windows=windows, 
            n_heads=n_heads, dropout=dropout
        )
        self.feed_forward = FeedForward(
            d_model=d_model, d_ff=d_ff, dropout=dropout
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.grassmann_mixing(x)
        x = self.feed_forward(x)
        return x
class GrassmannLM(nn.Module):
    """基于Grassmann流的语言模型"""
    def __init__(self, vocab_size: int = 30522, d_model: int = 256, 
                 n_layers: int = 6, r: int = 32, d_ff: int = 1024,
                 max_seq_len: int = 256, n_heads: int = 4, 
                 windows: List[int] = None, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        # 词嵌入
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        # Grassmann块
        if windows is None:
            if n_layers == 6:
                windows = [1, 2, 4, 8, 12, 16]
            else: # 12层
                windows = [1, 1, 2, 2, 4, 4, 8, 8, 12, 12, 16, 16]
        self.blocks = nn.ModuleList([
            GrassmannBlock(
                d_model=d_model, r=r, d_ff=d_ff,
                windows=windows if n_layers == 6 else [windows[i] for i in range(n_layers)],
                n_heads=n_heads, dropout=dropout
            ) for _ in range(n_layers)
        ])
        # 输出层
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        # 初始化权重
        self.apply(self._init_weights)
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        # 创建位置编码
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        # 嵌入层
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        # 通过Grassmann块
        for block in self.blocks:
            x = block(x)
        # 输出层
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
def load_wikitext_raw(data_dir: str) -> dict:
    """
    从本地目录加载wikitext-2-raw数据集
    参数:
        data_dir: 数据集目录，包含train-00000-of-00001.parquet等文件
    返回:
        dict: 包含'train', 'validation', 'test'的字典
    """
    data_dir = Path(data_dir)
    data = {}
    # 检查目录结构
    print(f"检查目录: {data_dir}")
    print(f"目录内容: {list(data_dir.glob('*'))}")
    # 可能的文件结构
    possible_files = {
        'train': ['train-00000-of-00001.parquet', 'wiki.train.raw'],
        'validation': ['validation-00000-of-00001.parquet', 'wiki.valid.raw'],
        'test': ['test-00000-of-00001.parquet', 'wiki.test.raw']
    }
    for split, filenames in possible_files.items():
        found = False
        for filename in filenames:
            file_path = data_dir / filename
            if file_path.exists():
                print(f"找到{split}文件: {file_path}")
                if filename.endswith('.parquet'):
                    # 读取parquet文件
                    df = pd.read_parquet(file_path)
                    # 假设文本在'text'列
                    if 'text' in df.columns:
                        texts = df['text'].tolist()
                    else:
                        # 如果没有'text'列，尝试第一列
                        texts = df.iloc[:, 0].tolist()
                elif filename.endswith('.raw'):
                    # 读取原始文本文件
                    with open(file_path, 'r', encoding='utf-8') as f:
                        texts = f.readlines()
                else:
                    raise ValueError(f"不支持的文件格式: {filename}")
                data[split] = texts
                found = True
                break
        if not found:
            # 尝试寻找子目录
            for subdir in ['wiki.train.raw', 'wiki.valid.raw', 'wiki.test.raw']:
                subdir_path = data_dir / subdir
                if subdir_path.exists() and subdir_path.is_dir():
                    parquet_files = list(subdir_path.glob('*.parquet'))
                    if parquet_files:
                        file_path = parquet_files[0]
                        print(f"在子目录中找到{split}文件: {file_path}")
                        df = pd.read_parquet(file_path)
                        if 'text' in df.columns:
                            texts = df['text'].tolist()
                        else:
                            texts = df.iloc[:, 0].tolist()
                        data[split] = texts
                        found = True
                        break
            if not found:
                # 如果找不到文件，创建一个空列表
                print(f"警告: 未找到{filenames}中的任何文件，创建空列表")
                data[split] = []
    print(f"数据集大小: train={len(data.get('train', []))}, "
          f"validation={len(data.get('validation', []))}, "
          f"test={len(data.get('test', []))}")
    return data
class TextDataset(Dataset):
    """文本数据集"""
    def __init__(self, texts, tokenizer, block_size=128):
        self.tokenizer = tokenizer
        self.block_size = block_size
        # 编码所有文本
        tokenized_texts = []
        for text in texts:
            if isinstance(text, str) and text.strip(): # 确保是字符串且非空
                tokens = tokenizer.encode(text, add_special_tokens=False)
                if tokens: # 确保有tokens
                    tokenized_texts.extend(tokens)
        self.tokens = tokenized_texts
        print(f"数据集token数量: {len(self.tokens)}")
    def __len__(self):
        return max(0, len(self.tokens) // self.block_size - 1)
    def __getitem__(self, idx):
        start_idx = idx * self.block_size
        end_idx = start_idx + self.block_size
        # 获取输入和目标（偏移一个位置）
        input_ids = self.tokens[start_idx:end_idx]
        target_ids = self.tokens[start_idx+1:end_idx+1]
        # 确保长度匹配
        if len(input_ids) < self.block_size:
            padding = [0] * (self.block_size - len(input_ids))
            input_ids = input_ids + padding
        if len(target_ids) < self.block_size:
            padding = [0] * (self.block_size - len(target_ids))
            target_ids = target_ids + padding
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(target_ids, dtype=torch.long)
        }
class SimpleTokenizer:
    """简单的分词器，用于演示"""
    def __init__(self, vocab_size=30522):
        self.vocab = {}
        self.reverse_vocab = {}
        self.vocab_size = vocab_size
        self.unk_token = 0
        self.pad_token = 0
    def encode(self, text, add_special_tokens=False):
        if not text or not isinstance(text, str):
            return []
        # 简单的空格分词
        words = text.lower().split()
        tokens = []
        for word in words:
            if word not in self.vocab:
                # 使用简单的哈希函数分配token id
                self.vocab[word] = hash(word) % (self.vocab_size - 1) + 1
            tokens.append(self.vocab[word])
        if add_special_tokens:
            tokens = [self.vocab.get('[CLS]', 101)] + tokens + [self.vocab.get('[SEP]', 102)]
        return tokens
def train_language_model(model, train_loader, val_loader, epochs=30, 
                        lr=3e-4, device='cuda'):
    """训练语言模型"""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    best_val_ppl = float('inf')
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_batches = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            optimizer.zero_grad()
            logits = model(input_ids)
            # 计算损失
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            train_batches += 1
            pbar.set_postfix({'loss': loss.item()})
        # 验证阶段
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]')
            for batch in pbar:
                input_ids = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                logits = model(input_ids)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                val_loss += loss.item()
                val_batches += 1
                pbar.set_postfix({'loss': loss.item()})
        # 计算困惑度
        train_ppl = math.exp(train_loss / train_batches) if train_batches > 0 else float('inf')
        val_ppl = math.exp(val_loss / val_batches) if val_batches > 0 else float('inf')
        print(f'\nEpoch {epoch+1}/{epochs}:')
        print(f' Train PPL: {train_ppl:.2f}, Val PPL: {val_ppl:.2f}')
        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            torch.save(model.state_dict(), 'best_grassmann_lm.pth')
            print(f' 保存最佳模型，验证困惑度: {val_ppl:.2f}')
        scheduler.step()
    return best_val_ppl
def evaluate_language_model(model, test_loader, device='cuda'):
    """评估语言模型"""
    model.eval()
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    test_loss = 0
    test_batches = 0
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            test_loss += loss.item()
            test_batches += 1
            pbar.set_postfix({'loss': loss.item()})
    test_ppl = math.exp(test_loss / test_batches) if test_batches > 0 else float('inf')
    print(f'Test Perplexity: {test_ppl:.2f}')
    return test_ppl
def main():
    """主函数：运行完整的实验"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')
    # 实验1：Wikitext-2语言建模
    print('\n' + '='*50)
    print('实验1: Wikitext-2语言建模')
    print('='*50)
    # 设置本地数据集路径
    data_dir = r"D:\Downloads\wikitext-2-raw-v1" # 修改为您的实际路径
    # 检查路径是否存在
    if not os.path.exists(data_dir):
        print(f"警告: 路径不存在: {data_dir}")
        # 尝试其他常见路径
        possible_paths = [
            r"./wikitext-2-raw-v1",
            r"./data/wikitext-2-raw-v1",
            r"../wikitext-2-raw-v1",
        ]
        for path in possible_paths:
            if os.path.exists(path):
                data_dir = path
                print(f"使用路径: {data_dir}")
                break
        if not os.path.exists(data_dir):
            print("未找到数据集目录，请修改main函数中的data_dir变量")
            return
    # 加载本地wikitext-2数据集
    print('从本地加载Wikitext-2数据集...')
    try:
        wikitext_data = load_wikitext_raw(data_dir)
    except Exception as e:
        print(f"加载数据集失败: {e}")
        print("\n尝试手动列出目录内容:")
        import glob
        print(glob.glob(f"{data_dir}/*"))
        return
    # 创建分词器
    tokenizer = SimpleTokenizer(vocab_size=30522)
    # 创建数据集
    print('创建数据集...')
    if 'train' in wikitext_data and wikitext_data['train']:
        train_dataset = TextDataset(wikitext_data['train'], tokenizer, block_size=128)
        val_dataset = TextDataset(wikitext_data['validation'], tokenizer, block_size=128)
        test_dataset = TextDataset(wikitext_data['test'], tokenizer, block_size=128)
        print(f'数据集大小: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}')
        if len(train_dataset) == 0:
            print("训练数据集为空，跳过训练")
            return
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True) # 进一步减少batch size
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        # 创建6层Grassmann语言模型
        print('创建Grassmann语言模型...')
        grassmann_lm = GrassmannLM(
            vocab_size=tokenizer.vocab_size,
            d_model=128, # 减少模型大小以节省内存
            n_layers=4, # 减少层数以节省内存
            r=16, # 减少r以节省内存
            d_ff=512, # 减少前馈网络维度
            max_seq_len=128,
            n_heads=2, # 减少头数
            windows=[1, 2, 4, 8] # 减少窗口数量
        )
        print(f'模型参数数量: {grassmann_lm.count_parameters():,}')
        # 训练模型
        print('\n开始训练语言模型...')
        best_val_ppl = train_language_model(
            grassmann_lm, train_loader, val_loader, 
            epochs=3, lr=1e-4, device=device # 进一步减少epochs
        )
        print(f'\n最佳验证困惑度: {best_val_ppl:.2f}')
        # 加载最佳模型
        if os.path.exists('best_grassmann_lm.pth'):
            grassmann_lm.load_state_dict(torch.load('best_grassmann_lm.pth', map_location=device))
        # 在测试集上评估
        if len(test_dataset) > 0:
            print('\n在测试集上评估...')
            test_ppl = evaluate_language_model(grassmann_lm, test_loader, device=device)
            print(f'\n实验结果:')
            print(f' 最佳验证困惑度: {best_val_ppl:.2f}')
            print(f' 测试困惑度: {test_ppl:.2f}')
        else:
            print("测试数据集为空，跳过评估")
    else:
        print("数据集加载失败或为空，跳过语言建模实验")
# 添加测试代码
def test_plucker_embedding():
    """测试Plücker嵌入"""
    print("测试Plücker嵌入...")
    r = 5
    plucker = PluckerEmbedding(r)
    # 测试二维输入
    u = torch.randn(3, r)
    v = torch.randn(3, r)
    p_2d = plucker(u, v)
    print(f"二维输入形状: {p_2d.shape}, 预期: (3, {r*(r-1)//2})")
    # 测试三维输入
    u = torch.randn(2, 10, r)
    v = torch.randn(2, 10, r)
    p_3d = plucker(u, v)
    print(f"三维输入形状: {p_3d.shape}, 预期: (2, 10, {r*(r-1)//2})")
    # 测试梯度
    u.requires_grad = True
    v.requires_grad = True
    p = plucker(u, v)
    loss = p.sum()
    loss.backward()
    print("梯度测试通过")
if __name__ == '__main__':
    # 设置工作目录
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    # 先运行测试
    test_plucker_embedding()
    # 运行主函数
    main()