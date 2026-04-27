"""
模型定义 - 包含RNN、LSTM、GRU、Transformer、CNN-LSTM、CNN-BiLSTM和Attention-LSTM七种模型
"""

import torch
import torch.nn as nn
import math
import config
import torch.nn.functional as F


class RNNModel(nn.Module):
    """RNN模型"""

    def __init__(self):
        super(RNNModel, self).__init__()
        self.hidden_dim = config.HIDDEN_DIM
        self.num_layers = config.NUM_LAYERS

        self.rnn = nn.RNN(
            input_size=config.INPUT_DIM,
            hidden_size=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            batch_first=True
        )
        self.fc = nn.Linear(config.HIDDEN_DIM, config.OUTPUT_DIM)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)
        out, _ = self.rnn(x, h0)
        out = self.fc(out[:, -1, :])
        return out


class LSTMModel(nn.Module):
    """LSTM模型"""

    def __init__(self):
        super(LSTMModel, self).__init__()
        self.hidden_dim = config.HIDDEN_DIM
        self.num_layers = config.NUM_LAYERS

        self.lstm = nn.LSTM(
            input_size=config.INPUT_DIM,
            hidden_size=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            batch_first=True
        )
        self.fc = nn.Linear(config.HIDDEN_DIM, config.OUTPUT_DIM)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)

        out, (hn, cn) = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


"""GRU模型"""
class GRUModel(nn.Module):


    def __init__(self):
        super(GRUModel, self).__init__()
        self.hidden_dim = config.HIDDEN_DIM
        self.num_layers = config.NUM_LAYERS

        self.gru = nn.GRU(
            input_size=config.INPUT_DIM,
            hidden_size=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            batch_first=True
        )
        self.fc = nn.Linear(config.HIDDEN_DIM, config.OUTPUT_DIM)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)
        out, _ = self.gru(x, h0)
        out = self.fc(out[:, -1, :])
        return out


class PositionalEncoding(nn.Module):
    """位置编码 - 正弦余弦位置编码 (兼容PyTorch 1.8)"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 注册为buffer (不需要梯度)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        # pe: (max_len, d_model) -> 取前seq_len行，扩展为 (1, seq_len, d_model)
        x = x + self.pe[:seq_len, :].unsqueeze(0)
        return self.dropout(x)


class TransformerModel(nn.Module):
    """Transformer模型 - 基于Transformer Encoder的时间序列预测 (兼容PyTorch 1.8)"""

    def __init__(self):
        super(TransformerModel, self).__init__()
        self.d_model = config.HIDDEN_DIM
        self.nhead = config.NHEAD
        self.num_layers = config.NUM_LAYERS
        self.dim_feedforward = config.DIM_FEEDFORWARD
        self.dropout = config.DROPOUT

        # 1. 线性嵌入层 (self.embedding)
        self.embedding = nn.Linear(config.INPUT_DIM, self.d_model)

        # 2. 位置编码层 (self.pos_encoder)
        self.pos_encoder = PositionalEncoding(self.d_model, self.dropout)

        # 3. Transformer编码器层定义 (PyTorch 1.8 不支持 batch_first)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
            # 注意：PyTorch 1.8 没有 batch_first 参数
        )

        # 4. Transformer编码器 (self.transformer_encoder)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers
        )

        # 5. 输出层/解码器 (self.decoder)
        self.decoder = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model // 2, config.OUTPUT_DIM)
        )

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size = x.size(0)
        seq_len = x.size(1)

        # 线性嵌入
        x = self.embedding(x)  # (batch, seq, d_model)

        # 位置编码
        x = self.pos_encoder(x)

        # PyTorch 1.8 需要手动转换维度: (batch, seq, d_model) -> (seq, batch, d_model)
        x = x.permute(1, 0, 2)  # (seq, batch, d_model)

        # Transformer Encoder
        out = self.transformer_encoder(x)  # (seq, batch, d_model)

        # 转换回 (batch, seq, d_model)
        out = out.permute(1, 0, 2)  # (batch, seq, d_model)

        # 取最后一个时间步，通过decoder输出
        out = self.decoder(out[:, -1, :])  # (batch, output_dim)

        return out


class CNNLSTMModel(nn.Module):
    """CNN-LSTM模型 - CNN提取特征，LSTM进行时序建模"""

    def __init__(self):
        super(CNNLSTMModel, self).__init__()
        self.hidden_dim = config.HIDDEN_DIM
        self.num_layers = config.NUM_LAYERS
        self.kernel_size = config.CNN_KERNEL_SIZE
        self.dropout_rate = config.CNN_DROPOUT

        # 计算padding保持序列长度
        self.padding = (self.kernel_size - 1) // 2

        # 1. 一维卷积层 (self.conv1)
        self.conv1 = nn.Conv1d(
            in_channels=config.INPUT_DIM,
            out_channels=self.hidden_dim, #//2？
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=True
        )

        # 2. ReLU激活函数 (self.relu)
        self.relu = nn.ReLU()

        # 3. 最大池化层 (self.pool)
        self.pool = nn.MaxPool1d(
            kernel_size=2,
            stride=1,
            padding=1
        )

        # 4. LSTM层 (self.lstm)
        self.lstm = nn.LSTM(
            input_size=self.hidden_dim,#//2？
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0
        )

        # 5. 全连接输出层 (self.fc) - 多个线性层、ReLU、Dropout
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, config.OUTPUT_DIM)
        )

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)

        # CNN部分: 调整为 (batch, channels, seq_len)
        x = x.permute(0, 2, 1)

        # 卷积 + ReLU + 池化
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # 调整回LSTM格式: (batch, seq_len, features)
        x = x.permute(0, 2, 1)

        # LSTM部分
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(config.DEVICE)

        out, (hn, cn) = self.lstm(x, (h0, c0))

        # 取最后一个时间步，通过全连接层输出
        out = self.fc(out[:, -1, :])

        return out


class Attention(nn.Module):
    """注意力机制模块 - 用于计算注意力权重"""

    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        # self.attn 定义了一个线性层，输入维度为 hidden_dim，输出维度为 1
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        """
        Args:
            lstm_out: (batch_size, seq_len, hidden_dim) - LSTM输出

        Returns:
            context: (batch_size, hidden_dim) - 加权后的上下文向量
            attn_weights: (batch_size, seq_len) - 注意力权重
        """
        # 计算注意力分数
        attn_scores = self.attn(lstm_out)  # (batch_size, seq_len, 1)
        attn_scores = attn_scores.squeeze(-1)  # (batch_size, seq_len)

        # 使用softmax计算注意力权重
        attn_weights = torch.softmax(attn_scores, dim=1)  # (batch_size, seq_len)

        # 加权求和得到上下文向量
        attn_weights = attn_weights.unsqueeze(-1)  # (batch_size, seq_len, 1)
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (batch_size, hidden_dim)

        return context, attn_weights.squeeze(-1)


class AttentionLSTMModel(nn.Module):
    """Attention-LSTM模型 - LSTM + 注意力机制"""

    def __init__(self):
        super(AttentionLSTMModel, self).__init__()
        self.hidden_dim = config.HIDDEN_DIM
        self.num_layers = config.NUM_LAYERS
        self.dropout_rate = config.ATTENTION_DROPOUT

        # 1. LSTM层 (self.lstm)
        self.lstm = nn.LSTM(
            input_size=config.INPUT_DIM,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0
        )

        # 2. 注意力层 (self.attention) - 实例化Attention类
        self.attention = Attention(self.hidden_dim)

        # 3. 全连接输出层 (self.fc) - 多个线性层、ReLU、Dropout
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, config.OUTPUT_DIM)
        )

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_dim)

        Returns:
            out: (batch_size, output_dim)
        """
        # LSTM前向传播
        # lstm_out: (batch_size, seq_len, hidden_dim)
        lstm_out, (hn, cn) = self.lstm(x)

        # 注意力机制 - 得到加权后的上下文向量和注意力权重
        context, attn_weights = self.attention(lstm_out)
        # context: (batch_size, hidden_dim)
        # attn_weights: (batch_size, seq_len)

        # 通过全连接层输出
        out = self.fc(context)  # (batch_size, output_dim)

        return out


class CNNBiLSTMModel(nn.Module):
    """
    CNN-BiLSTM模型 - 严格遵循文档要求
    参数：
        - CNN输出通道数 = hidden_dim (64)
        - 池化层: kernel_size=2, stride=1, padding=1
        - 双向LSTM: hidden_size=hidden_dim, num_layers=2, dropout=0.2
        - 全连接层: hidden_dim*2 -> hidden_dim -> output_dim
    """

    def __init__(self):
        super(CNNBiLSTMModel, self).__init__()

        self.input_dim = config.INPUT_DIM
        self.hidden_dim = config.HIDDEN_DIM
        self.output_dim = config.OUTPUT_DIM
        self.num_layers = config.NUM_LAYERS
        self.kernel_size = config.CNN_BILSTM_KERNEL_SIZE
        self.dropout_rate = config.CNN_BILSTM_DROPOUT

        # 一维卷积层 (输出通道 = hidden_dim)
        self.conv1 = nn.Conv1d(
            in_channels=self.input_dim,
            out_channels=self.hidden_dim,          #
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,         # 保持序列长度
            bias=True
        )
        self.relu = nn.ReLU()
        # 最大池化层 (kernel_size=2, stride=1, padding=1)

        self.pool = nn.MaxPool1d(
            kernel_size=2,
            stride=1,
            padding=1
        )

        #self.bn1 = nn.BatchNorm1d(self.hidden_dim)
        # 双向LSTM
        self.bilstm = nn.LSTM(
            input_size=self.hidden_dim,#
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0
        )

        # 全连接输出层 (输入为 hidden_dim*2)
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.output_dim)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        # 转换为CNN输入格式 (batch, channels, seq_len)
        x = x.permute(0, 2, 1)

        # CNN特征提取
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        #x = self.bn1(x)

        # 转换回LSTM格式 (batch, seq_len, features)
        x = x.permute(0, 2, 1)

        # 双向LSTM需要初始化 2*num_layers 层隐藏状态
        batch_size = x.size(0)
        h0 = torch.zeros(
            self.num_layers * 2, batch_size, self.hidden_dim,
            device=x.device, dtype=x.dtype
        )
        c0 = torch.zeros(
            self.num_layers * 2, batch_size, self.hidden_dim,
            device=x.device, dtype=x.dtype
        )
        out, _ = self.bilstm(x, (h0, c0))   # out: (batch, seq_len, hidden_dim*2)

        # 取最后一个时间步
        out = out[:, -1, :]                 # (batch, hidden_dim*2)

        # 全连接输出
        out = self.fc(out)                  # (batch, output_dim)
        return out




def get_model(model_type=None):
    """
    模型工厂函数
    Args:
        model_type: 'RNN'、'LSTM'、'GRU'、'Transformer'、'CNN-LSTM' 、'CNN-BiLSTM'或 'Attention-LSTM'，默认使用config.MODEL_TYPE
    """
    if model_type is None:
        model_type = config.MODEL_TYPE

    if model_type == 'LSTM':
        return LSTMModel()
    elif model_type == 'RNN':
        return RNNModel()
    elif model_type == 'GRU':
        return GRUModel()
    elif model_type == 'Transformer':
        return TransformerModel()
    elif model_type == 'CNN-LSTM':
        return CNNLSTMModel()
    elif model_type == 'Attention-LSTM':
        return AttentionLSTMModel()
    elif model_type == 'CNN-BiLSTM':
        return CNNBiLSTMModel()
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")