"""
训练模型 - 2022年数据
"""

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
import config
from data_utils import preprocess_2022
from model import get_model


def train():
    # 创建输出目录
    config.create_directories()

    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    print("=" * 60)
    print(f"开始训练 {config.MODEL_TYPE} 模型")
    print("=" * 60)

    # 预处理数据
    print("\n预处理2022年数据...")
    data = preprocess_2022(
        config.DATA_2022_PATH,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        look_back=config.LOOK_BACK,
        visualize=True
    )

    print(f"\n训练集: {len(data['X_train'])} 样本")
    print(f"验证集: {len(data['X_val'])} 样本")
    print(f"测试集: {len(data['X_test'])} 样本")

    # 测试集预览
    plt.rcParams['font.sans-serif'] = [config.FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    plt.figure(figsize=(20, 6))
    plt.plot(data['Y_test'], label='Actual', marker='x', markersize=2)
    plt.xlabel('Time')
    plt.ylabel('Value (Normalized)')
    plt.title('2022年测试集实际值预览')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{config.FIGURES_DIR}/2022_test_preview.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 转Tensor
    X_train = torch.tensor(data['X_train'], dtype=torch.float32).to(config.DEVICE)
    Y_train = torch.tensor(data['Y_train'], dtype=torch.float32).unsqueeze(1).to(config.DEVICE)
    X_val = torch.tensor(data['X_val'], dtype=torch.float32).to(config.DEVICE)
    Y_val = torch.tensor(data['Y_val'], dtype=torch.float32).unsqueeze(1).to(config.DEVICE)

    # 创建模型
    model = get_model().to(config.DEVICE)
    criterion = nn.MSELoss()
    #optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # 根据模型类型选择优化器参数
    if config.MODEL_TYPE in ['Transformer', 'CNN-LSTM', 'Attention-LSTM', 'CNN-BiLSTM']:
        # Transformer 和 CNN-LSTM 使用 weight_decay
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        print(f"  使用 Adam + weight_decay={config.WEIGHT_DECAY}")
    else:
        # RNN/LSTM/GRU 不使用 weight_decay
        optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # ==================== 添加学习率调度器 ====================
    # 当验证损失连续5个epoch未改善时，学习率乘以0.5
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',       # 监控验证损失的最小值
        factor=0.5,       # 学习率衰减因子
        patience=5,       # 耐心值（符合文档表4.20）
        verbose=True,     # 打印学习率更新信息
        min_lr=1e-7       # 最小学习率下限
    )

    print(f"\n模型: {config.MODEL_TYPE}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"训练: {config.NUM_EPOCHS}轮, 批次{config.BATCH_SIZE}")
    print(f"学习率调度: ReduceLROnPlateau (factor=0.5, patience=5)")
    print("=" * 60)

    train_losses, val_losses = [], []
    best_rmse = float('inf')
    no_improve = 0

    for epoch in range(config.NUM_EPOCHS):
        # 训练
        model.train()
        epoch_loss, n_batches = 0, 0

        for i in range(0, len(X_train), config.BATCH_SIZE):
            batch_x = X_train[i:i+config.BATCH_SIZE]
            batch_y = Y_train[i:i+config.BATCH_SIZE]

            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.CLIP_VALUE)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / n_batches

        # 验证
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for i in range(0, len(X_val), config.BATCH_SIZE):
                output = model(X_val[i:i+config.BATCH_SIZE])
                val_loss += criterion(output, Y_val[i:i+config.BATCH_SIZE]).item() * len(output)
            val_loss /= len(X_val)
            val_rmse = sqrt(val_loss)

        train_losses.append(avg_train_loss)
        val_losses.append(val_loss)

        # 学习率调度器更新（基于验证损失）
        scheduler.step(val_loss)

        # 保存最佳
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_rmse': best_rmse,
                'config': {
                    'model_type': config.MODEL_TYPE,
                    'input_dim': config.INPUT_DIM,
                    'hidden_dim': config.HIDDEN_DIM,
                    'output_dim': config.OUTPUT_DIM,
                    'num_layers': config.NUM_LAYERS
                }
            }, config.MODEL_PATH)
            print(f"Epoch {epoch+1:3d}: ✓ 保存最佳模型，验证RMSE={val_rmse:.4f}")
            no_improve = 0
        else:
            no_improve += 1
        """
        if no_improve >= config.PATIENCE:
            print(f"\n早停触发！{config.PATIENCE}轮无改善")
            break
        """
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}: 训练损失={avg_train_loss:.6f}, 验证RMSE={val_rmse:.4f}")

    # 绘制训练损失曲线
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(train_losses, label='训练损失', marker='o', markersize=3)
    axes[0].plot(val_losses, label='验证损失', marker='x', markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{config.MODEL_TYPE} 训练与验证损失')
    axes[0].legend()
    axes[0].grid(True)

    val_rmses = [sqrt(v) for v in val_losses]
    axes[1].plot(val_rmses, label='验证RMSE', color='orange', marker='x', markersize=3)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('RMSE')
    axes[1].set_title(f'{config.MODEL_TYPE} 验证集RMSE')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(f'{config.FIGURES_DIR}/loss_curve.png', dpi=150)
    plt.show()

    print(f"\n{'=' * 60}")
    print(f"训练完成！最佳验证RMSE: {best_rmse:.4f}")
    print(f"{'=' * 60}")

    # 加载最佳模型，在2022测试集上预测
    print(f"\n加载最佳模型，在2022年测试集上预测...")
    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    X_test = torch.tensor(data['X_test'], dtype=torch.float32).to(config.DEVICE)
    with torch.no_grad():
        Y_pred_norm = model(X_test).cpu().numpy()

    pmin, pmax = data['power_min'], data['power_max']
    Y_pred = Y_pred_norm * (pmax - pmin) + pmin
    Y_true = data['Y_test'] * (pmax - pmin) + pmin

    # 测试集可视化
    # 1. 全区间
    plt.figure(figsize=(20, 6))
    plt.plot(Y_pred, label='Predicted', marker='o', markersize=2)
    plt.plot(Y_true, label='Actual', marker='x', markersize=2)
    plt.xlabel('Time')
    plt.ylabel('Value (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集预测（全区间）')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{config.FIGURES_DIR}/2022_traintest_full.png', dpi=150)
    plt.show()

    # 2. 细节（100-400）
    plt.figure(figsize=(20, 12))
    plt.plot(Y_pred[100:400], label='Predicted', marker='o', markersize=3)
    plt.plot(Y_true[100:400], label='Actual', marker='x', markersize=3)
    plt.xlabel('Time')
    plt.ylabel('Value (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集预测细节（100-400）')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{config.FIGURES_DIR}/2022_traintest_detail.png', dpi=150)
    plt.show()

    # 计算指标
    mse = np.mean((Y_true - Y_pred.flatten()) ** 2)
    rmse = sqrt(mse)
    mae = np.mean(np.abs(Y_true - Y_pred.flatten()))
    ss_res = np.sum((Y_true - Y_pred.flatten()) ** 2)
    ss_tot = np.sum((Y_true - np.mean(Y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot

    print(f"\n2022年测试集预测结果：")
    print(f"  RMSE: {rmse:.4f} kW, MAE: {mae:.4f} kW, R²: {r2:.4f}")
    print(f"\n所有文件保存到: {config.OUTPUT_DIR}/")
    print(f"  - 图片: {config.FIGURES_DIR}/")
    print(f"  - 模型: {config.MODEL_PATH}")


if __name__ == "__main__":
    train()