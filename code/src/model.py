import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GatedLinearUnit(nn.Module):
    """
    GLU 控制门机制：通过门控单元实现特征选择性通过。
    """
    def __init__(self, input_dim):
        super(GatedLinearUnit, self).__init__()
        self.fc = nn.Linear(input_dim, input_dim * 2)

    def forward(self, x):
        x = self.fc(x)
        x, gate = x.chunk(2, dim=-1)
        return x * torch.sigmoid(gate)

class GatedResidualNetwork(nn.Module):
    """
    GRN (Gated Residual Network)：集成门控单元的残差网络。
    有效平衡模型复杂度，防止深度网络中的特征过度平滑。
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super(GatedResidualNetwork, self).__init__()
        self.skip_connection = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.glu = GatedLinearUnit(output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = self.skip_connection(x)
        x = F.elu(self.fc1(x))
        x = self.fc2(x)
        x = self.dropout(x)
        x = self.glu(x)
        return self.layer_norm(x + residual)

class PositionalEncoding(nn.Module):
    """
    标准正余弦位置编码：为 Transformer 提供序列的时序相对关系。
    """
    def __init__(self, d_model, dropout=0.1, max_len=100):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class StockTransformer(nn.Module):
    """
    混合时序与跨截面注意力网络 (Hybrid Temporal-Cross Attention Network)。
    专门针对多因子截面排序任务设计。
    """
    def __init__(self, input_dim, config, num_stocks):
        super(StockTransformer, self).__init__()
        self.config = config
        d_model = config['d_model']
        
        # 特征选择层：利用 GRN 进行因子映射与去噪
        self.feature_gate = GatedResidualNetwork(input_dim, d_model, d_model, config['dropout'])
        self.pos_encoder = PositionalEncoding(d_model, config['dropout'], config['sequence_length'])
        
        # 时序编码层：采用 Pre-LN 结构的 Transformer 提取历史动态特征
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=config['nhead'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'], batch_first=True, norm_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        
        # 时序池化与特征聚合
        self.temporal_aggregator = nn.Sequential(
            GatedResidualNetwork(d_model, d_model, d_model, config['dropout']),
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1)
        )
        
        # 跨股票相互作用层：模拟截面股票间的相对博弈关系
        self.cross_stock_attn = nn.MultiheadAttention(d_model, config['nhead'], dropout=config['dropout'], batch_first=True)
        self.cross_stock_norm = nn.LayerNorm(d_model)
        
        # 输出头：回归选股打分
        self.output_head = nn.Sequential(
            GatedResidualNetwork(d_model, d_model // 2, d_model // 4, config['dropout']),
            nn.Linear(d_model // 4, 1)
        )
        self._init_weights()

    def _init_weights(self):
        """正交初始化：有利于缓解深度网络梯度消失，加速收敛"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, src):
        # src shape: [batch, num_stocks, seq_len, features]
        b, n, l, f = src.size()
        x = src.view(b * n, l, f)
        
        # 1. 单股时序表征提取
        x = self.feature_gate(x)
        x = self.pos_encoder(x)
        x = self.temporal_encoder(x)
        
        # 2. 注意力池化：对序列不同时间步赋予不同权重
        # 注意：此处原逻辑动态创建了模块，建议使用 self.temporal_aggregator 前两层处理
        gate_feat = self.temporal_aggregator[0](x) 
        attn_weights = self.temporal_aggregator[1:](gate_feat)
        x = torch.sum(x * attn_weights, dim=1).view(b, n, -1)
        
        # 3. 截面相互作用：Multi-head Attention 捕捉股票相关性
        res = x
        x_attn, _ = self.cross_stock_attn(x, x, x)
        x = self.cross_stock_norm(x_attn + res).view(b * n, -1)
        
        # 4. 排序评分输出
        return self.output_head(x).view(b, n)