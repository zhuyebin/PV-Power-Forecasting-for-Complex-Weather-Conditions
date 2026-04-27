"""
配置文件 - 支持多种模型
"""

import torch
import os

# ==================== 基础配置 ====================
RANDOM_SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型类型选择: 'RNN' 、 'LSTM'、'GRU'、'Transformer'、'CNN-LSTM'、'Attention-LSTM'、'CNN-BiLSTM'
MODEL_TYPE = 'CNN-BiLSTM'  # 修改这里切换模型

# 数据路径
DATA_2022_PATH = r'new2022.csv'
DATA_2023_PATH = r'new2023.csv'

# 输出目录（自动创建）
OUTPUT_DIR = f'output_{MODEL_TYPE.lower()}'  # 如: output_lstm 或 output_rnn

# 子目录路径（自动创建）
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')      # 图片
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')        # 模型文件
DATA_DIR = os.path.join(OUTPUT_DIR, 'data')            # 预处理数据

# 模型保存路径
MODEL_PATH = os.path.join(MODELS_DIR, f'best_model_2022_{MODEL_TYPE.lower()}.pt')

# ==================== 数据参数 ====================
LOOK_BACK = 24
POWER_THRESHOLD = 2
RAIN_THRESHOLD = 1

# ==================== 模型参数 ====================
INPUT_DIM = 10
HIDDEN_DIM = 64 #
OUTPUT_DIM = 1
NUM_LAYERS = 2 #

# GRU 专属参数
#GRU_DROPOUT=0.3          # Dropout 率

# Transformer 专属参数
NHEAD = 4                # 多头注意力头数
DIM_FEEDFORWARD = 128    # 前馈网络维度
DROPOUT = 0.1            # Dropout 率

# CNN-LSTM 专属参数
CNN_KERNEL_SIZE = 3      # CNN卷积核大小
CNN_DROPOUT = 0.2       # CNN-LSTM的Dropout率

# Attention-LSTM 专属参数
ATTENTION_DROPOUT = 0.2  # Attention-LSTM的Dropout率

# CNN-BiLSTM 专属参数
CNN_BILSTM_KERNEL_SIZE = 3   # CNN卷积核大小
CNN_BILSTM_DROPOUT = 0.2     ## CNN-BiLSTM的Dropout率

# ==================== 训练参数 ====================
NUM_EPOCHS = 50
BATCH_SIZE = 32#
CLIP_VALUE = 1
LEARNING_RATE = 0.0002 #
PATIENCE = 10

WEIGHT_DECAY = 1e-5      # 使用的权重衰减

# ==================== 数据划分 ====================
TRAIN_RATIO = 0.7
VAL_RATIO = 0.12

# ==================== 绘图配置 ====================
FONT_FAMILY = 'SimHei'


def create_directories():
    """创建所有输出目录"""
    dirs = [OUTPUT_DIR, FIGURES_DIR, MODELS_DIR, DATA_DIR]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"输出目录: {OUTPUT_DIR}/")
    print(f"  - 图片: {FIGURES_DIR}/")
    print(f"  - 模型: {MODELS_DIR}/")
    print(f"  - 数据: {DATA_DIR}/")