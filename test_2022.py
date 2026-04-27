"""
评估2022年测试集（18%）
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
import config
from data_utils import preprocess_2022
from model import get_model


def load_trained_model():
    """加载训练好的模型"""
    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE)

    model = get_model(checkpoint['config']['model_type']).to(config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"模型加载成功: {checkpoint['config']['model_type']}")
    print(f"  最佳验证RMSE: {checkpoint['best_rmse']:.4f}")

    return model


def evaluate_2022_test(model, data):
    """在2022年测试集上评估"""
    print(f"\n{'=' * 60}")
    print(f"{config.MODEL_TYPE} - 2022年测试集评估（18%）")
    print(f"{'=' * 60}")

    X_test = torch.tensor(data['X_test'], dtype=torch.float32).to(config.DEVICE)
    Y_test = data['Y_test']
    power_min = data['power_min']
    power_max = data['power_max']

    print(f"测试样本数: {len(Y_test)}")

    with torch.no_grad():
        Y_pred_norm = model(X_test).cpu().numpy()

    rmse_norm = sqrt(np.mean((Y_test - Y_pred_norm.flatten()) ** 2))

    Y_pred = Y_pred_norm * (power_max - power_min) + power_min
    Y_true = Y_test * (power_max - power_min) + power_min

    mse = np.mean((Y_true - Y_pred.flatten()) ** 2)
    rmse = sqrt(mse)
    mae = np.mean(np.abs(Y_true - Y_pred.flatten()))
    ss_res = np.sum((Y_true - Y_pred.flatten()) ** 2)
    ss_tot = np.sum((Y_true - np.mean(Y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot

    print(f"\n评估结果:")
    print(f"  归一化 RMSE: {rmse_norm:.4f}")
    print(f"  RMSE: {rmse:.4f} kW")
    print(f"  MAE:  {mae:.4f} kW")
    print(f"  R²:   {r2:.4f}")

    return Y_pred, Y_true


def visualize_2022(Y_pred, Y_true, power_max):
    """可视化2022年测试集结果 - 保存到模型专属目录"""
    plt.rcParams['font.sans-serif'] = [config.FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    save_dir = config.FIGURES_DIR

    # 1. 概览
    n_show = min(2000, len(Y_true))
    plt.figure(figsize=(20, 6))
    plt.plot(Y_true[:n_show], label='真实值', alpha=0.8)
    plt.plot(Y_pred[:n_show], label='预测值', alpha=0.8)
    plt.xlabel('时间步')
    plt.ylabel('功率 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集（前{n_show}点）')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2022_test_overview.png', dpi=150)
    plt.show()

    # 2. 细节
    start, end = 100, 400
    plt.figure(figsize=(15, 5))
    plt.plot(range(start, end), Y_true[start:end], label='真实值', marker='x', markersize=3)
    plt.plot(range(start, end), Y_pred[start:end], label='预测值', marker='o', markersize=3)
    plt.xlabel('时间步')
    plt.ylabel('功率 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集细节')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2022_test_detail.png', dpi=150)
    plt.show()

    # 3. 散点图
    sample_idx = np.random.choice(len(Y_true), min(2000, len(Y_true)), replace=False)
    plt.figure(figsize=(8, 8))
    plt.scatter(Y_true[sample_idx], Y_pred[sample_idx], alpha=0.3, s=10)
    plt.plot([0, power_max], [0, power_max], 'r--', label='完美预测线')
    plt.xlabel('真实功率 (kW)')
    plt.ylabel('预测功率 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集散点图')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2022_test_scatter.png', dpi=150)
    plt.show()

    # 4. 误差
    error = Y_pred.flatten() - Y_true
    plt.figure(figsize=(20, 6))
    plt.plot(error[:2000], alpha=0.6, color='red')
    plt.axhline(y=0, color='black', linestyle='--')
    plt.xlabel('时间步')
    plt.ylabel('误差 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2022年测试集误差')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2022_test_error.png', dpi=150)
    plt.show()

    print(f"\n2022年测试集可视化保存到: {save_dir}/2022_test_*.png")


def main():
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    print("=" * 60)
    print(f"{config.MODEL_TYPE} 模型 - 2022年测试集评估")
    print("=" * 60)

    model = load_trained_model()

    print("\n加载2022年数据...")
    data = preprocess_2022(
        config.DATA_2022_PATH,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        look_back=config.LOOK_BACK,
        visualize=False  # 避免重复生成数据探索图
    )

    Y_pred, Y_true = evaluate_2022_test(model, data)
    visualize_2022(Y_pred, Y_true, data['power_max'])

    print(f"\n评估完成！所有结果在: {config.OUTPUT_DIR}/")


if __name__ == "__main__":
    main()