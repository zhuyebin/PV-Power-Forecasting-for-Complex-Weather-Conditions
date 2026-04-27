"""
预测2023年全年数据 - 分批处理版本（含归一化数据输出）
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  # 新增：用于保存CSV
from math import sqrt
import config
from data_utils import preprocess_2023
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


def predict_2023(model, data):
    """在2023年全年数据上预测 - 分批处理避免OOM"""
    print(f"\n{'=' * 60}")
    print(f"{config.MODEL_TYPE} - 2023年全年数据预测")
    print(f"{'=' * 60}")

    X_all = data['X']  # (样本数, 24, 10)
    Y = data['Y']  # 归一化后的真实值 [0, 1]
    power_min = data['power_min']
    power_max = data['power_max']

    print(f"2023年样本数: {len(Y)}")
    print(f"功率范围: [{power_min:.2f}, {power_max:.2f}] kW")
    print(f"数据形状: X={X_all.shape}, Y={Y.shape}")

    # ========== 分批预测，避免GPU显存不足 ==========
    batch_size = 256
    Y_pred_list = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_all), batch_size):
            batch_x = X_all[i:i + batch_size]
            batch_x = torch.tensor(batch_x, dtype=torch.float32).to(config.DEVICE)
            batch_pred = model(batch_x).cpu().numpy()
            Y_pred_list.append(batch_pred)
            del batch_x
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (i // batch_size) % 20 == 0 or i + batch_size >= len(X_all):
                print(f"  预测进度: {min(i + batch_size, len(X_all))}/{len(X_all)}")

    # 合并所有批次结果 - 这是归一化预测值 [0, 1]
    Y_pred_norm = np.concatenate(Y_pred_list, axis=0).flatten()
    Y_true_norm = Y.flatten()
    # ===============================================

    # ========== 【新增】计算归一化指标 ==========
    mse_norm = np.mean((Y_true_norm - Y_pred_norm) ** 2)
    rmse_norm = sqrt(mse_norm)
    mae_norm = np.mean(np.abs(Y_true_norm - Y_pred_norm))
    ss_res_norm = np.sum((Y_true_norm - Y_pred_norm) ** 2)
    ss_tot_norm = np.sum((Y_true_norm - np.mean(Y_true_norm)) ** 2)
    r2_norm = 1 - ss_res_norm / ss_tot_norm

    # 归一化百分比误差
    mape_norm = np.mean(np.abs((Y_true_norm - Y_pred_norm) / (Y_true_norm + 1e-8))) * 100
    # ===========================================

    # ========== 反归一化到原始功率单位 ==========
    Y_pred = Y_pred_norm * (power_max - power_min) + power_min
    Y_true = Y_true_norm * (power_max - power_min) + power_min

    # 物理单位指标
    mse = np.mean((Y_true - Y_pred) ** 2)
    rmse = sqrt(mse)
    mae = np.mean(np.abs(Y_true - Y_pred))
    ss_res = np.sum((Y_true - Y_pred) ** 2)
    ss_tot = np.sum((Y_true - np.mean(Y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    mape = np.mean(np.abs((Y_true - Y_pred) / (Y_true + 1e-8))) * 100
    # ===========================================

    # ========== 【新增】打印对比结果 ==========
    print(f"\n{'=' * 40}")
    print(f"【归一化空间结果】[0, 1] 范围")
    print(f"{'=' * 40}")
    print(f"  MSE:   {mse_norm:.6f}")
    print(f"  RMSE:  {rmse_norm:.6f}")
    print(f"  MAE:   {mae_norm:.6f}")
    print(f"  R²:    {r2_norm:.6f}")
    print(f"  MAPE:  {mape_norm:.2f}%")

    print(f"\n{'=' * 40}")
    print(f"【物理单位结果】kW 范围")
    print(f"{'=' * 40}")
    print(f"  MSE:   {mse:.4f} kW²")
    print(f"  RMSE:  {rmse:.4f} kW")
    print(f"  MAE:   {mae:.4f} kW")
    print(f"  R²:    {r2:.6f}")
    print(f"  MAPE:  {mape:.2f}%")
    print(f"{'=' * 40}")

    # ========== 【新增】保存归一化数据 ==========
    save_normalized_data(Y_pred_norm, Y_true_norm, Y_pred, Y_true,
                         rmse_norm, mae_norm, r2_norm,
                         rmse, mae, r2)
    # ===========================================

    return Y_pred, Y_true, Y_pred_norm, Y_true_norm  # 返回归一化数据供可视化使用


def save_normalized_data(Y_pred_norm, Y_true_norm, Y_pred, Y_true,
                         rmse_norm, mae_norm, r2_norm,
                         rmse, mae, r2):
    """【新增】保存归一化预测结果到文件"""

    # 1. 保存详细数据为CSV
    df = pd.DataFrame({
        'timestamp_idx': range(len(Y_pred_norm)),
        'y_true_normalized': Y_true_norm,  # 归一化真实值 [0,1]
        'y_pred_normalized': Y_pred_norm,  # 归一化预测值 [0,1]
        'y_true_kw': Y_true,  # 物理单位真实值 (kW)
        'y_pred_kw': Y_pred,  # 物理单位预测值 (kW)
        'error_normalized': Y_true_norm - Y_pred_norm,  # 归一化误差
        'error_kw': Y_true - Y_pred,  # 物理单位误差 (kW)
        'abs_error_normalized': np.abs(Y_true_norm - Y_pred_norm),
        'abs_error_kw': np.abs(Y_true - Y_pred),
    })

    csv_path = f"{config.OUTPUT_DIR}/2023_prediction_results.csv"
    df.to_csv(csv_path, index=False, float_format='%.6f')
    print(f"\n【数据保存】详细预测结果: {csv_path}")
    print(f"  包含列: {list(df.columns)}")
    print(f"  样本数: {len(df)}")

    # 2. 保存统计摘要
    summary = {
        'metric': ['MSE', 'RMSE', 'MAE', 'R²', 'MAPE(%)'],
        'normalized': [f"{np.mean((Y_true_norm - Y_pred_norm) ** 2):.6f}",
                       f"{rmse_norm:.6f}",
                       f"{mae_norm:.6f}",
                       f"{r2_norm:.6f}",
                       f"{np.mean(np.abs((Y_true_norm - Y_pred_norm) / (Y_true_norm + 1e-8))) * 100:.2f}"],
        'physical_unit(kW)': [f"{np.mean((Y_true - Y_pred) ** 2):.4f}",
                              f"{rmse:.4f}",
                              f"{mae:.4f}",
                              f"{r2:.6f}",
                              f"{np.mean(np.abs((Y_true - Y_pred) / (Y_true + 1e-8))) * 100:.2f}"]
    }
    df_summary = pd.DataFrame(summary)
    summary_path = f"{config.OUTPUT_DIR}/2023_metrics_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"【数据保存】指标摘要: {summary_path}")

    # 3. 保存归一化范围统计
    stats_norm = {
        'variable': ['y_true_normalized', 'y_pred_normalized', 'error_normalized'],
        'min': [float(Y_true_norm.min()), float(Y_pred_norm.min()), float((Y_true_norm - Y_pred_norm).min())],
        'max': [float(Y_true_norm.max()), float(Y_pred_norm.max()), float((Y_true_norm - Y_pred_norm).max())],
        'mean': [float(Y_true_norm.mean()), float(Y_pred_norm.mean()), float((Y_true_norm - Y_pred_norm).mean())],
        'std': [float(Y_true_norm.std()), float(Y_pred_norm.std()), float((Y_true_norm - Y_pred_norm).std())],
    }
    df_stats = pd.DataFrame(stats_norm)
    stats_path = f"{config.OUTPUT_DIR}/2023_normalized_stats.csv"
    df_stats.to_csv(stats_path, index=False)
    print(f"【数据保存】归一化统计: {stats_path}")


def visualize_2023(Y_pred, Y_true, Y_pred_norm, Y_true_norm, power_max):
    """可视化2023年预测结果 - 包含归一化可视化"""
    plt.rcParams['font.sans-serif'] = [config.FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False
    save_dir = config.FIGURES_DIR

    # ========== 【原有】物理单位可视化 ==========
    # 1. 全年概览 (kW)
    n_show = min(5000, len(Y_true))
    indices = np.linspace(0, len(Y_true) - 1, n_show, dtype=int)
    plt.figure(figsize=(20, 6))
    plt.plot(indices, Y_true[indices], label='真实值', alpha=0.8, linewidth=1)
    plt.plot(indices, Y_pred[indices], label='预测值', alpha=0.8, linewidth=1)
    plt.xlabel('时间步')
    plt.ylabel('功率 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2023年全年预测 (物理单位)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2023_pred_overview_kw.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 2. 散点图 (kW)
    sample_idx = np.random.choice(len(Y_true), min(5000, len(Y_true)), replace=False)
    plt.figure(figsize=(8, 8))
    plt.scatter(Y_true[sample_idx], Y_pred[sample_idx], alpha=0.3, s=10)
    plt.plot([0, power_max], [0, power_max], 'r--', label='完美预测线')
    plt.xlabel('真实功率 (kW)')
    plt.ylabel('预测功率 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2023年散点图 (物理单位)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2023_pred_scatter_kw.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ========== 【新增】归一化空间可视化 ==========
    print(f"\n{'=' * 40}")
    print("【生成归一化空间可视化】")
    print(f"{'=' * 40}")

    # 3. 归一化全年概览 [0,1]
    plt.figure(figsize=(20, 6))
    plt.plot(indices, Y_true_norm[indices], label='真实值 (归一化)', alpha=0.8, linewidth=1, color='blue')
    plt.plot(indices, Y_pred_norm[indices], label='预测值 (归一化)', alpha=0.8, linewidth=1, color='orange')
    plt.xlabel('时间步')
    plt.ylabel('功率 (归一化值)')
    plt.title(f'{config.MODEL_TYPE} - 2023年全年预测 (归一化空间 [0,1])')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.1, 1.1)  # 固定y轴范围显示
    plt.savefig(f'{save_dir}/2023_pred_overview_normalized.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 4. 归一化散点图 [0,1] x [0,1]
    plt.figure(figsize=(8, 8))
    plt.scatter(Y_true_norm[sample_idx], Y_pred_norm[sample_idx], alpha=0.3, s=10, c='green')
    plt.plot([0, 1], [0, 1], 'r--', label='完美预测线 (y=x)', linewidth=2)
    plt.xlabel('真实值 (归一化)')
    plt.ylabel('预测值 (归一化)')
    plt.title(f'{config.MODEL_TYPE} - 2023年散点图 (归一化空间)')
    plt.xlim(-0.1, 1.1)
    plt.ylim(-0.1, 1.1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.gca().set_aspect('equal')  # 保持1:1比例
    plt.savefig(f'{save_dir}/2023_pred_scatter_normalized.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 5. 归一化误差分布直方图
    error_norm = Y_true_norm - Y_pred_norm
    plt.figure(figsize=(12, 5))
    plt.hist(error_norm, bins=100, alpha=0.7, color='purple', edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零误差线')
    plt.xlabel('归一化误差 (真实值 - 预测值)')
    plt.ylabel('频数')
    plt.title(f'{config.MODEL_TYPE} - 归一化误差分布 (均值={error_norm.mean():.4f}, 标准差={error_norm.std():.4f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2023_pred_error_dist_normalized.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 6. 物理单位误差分布对比
    error_kw = Y_true - Y_pred
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # 归一化误差
    axes[0].hist(error_norm, bins=100, alpha=0.7, color='blue', edgecolor='black')
    axes[0].axvline(x=0, color='red', linestyle='--')
    axes[0].set_xlabel('归一化误差')
    axes[0].set_ylabel('频数')
    axes[0].set_title(f'归一化空间误差分布\nRMSE={sqrt(np.mean(error_norm ** 2)):.4f}')
    axes[0].grid(True, alpha=0.3)

    # 物理单位误差
    axes[1].hist(error_kw, bins=100, alpha=0.7, color='green', edgecolor='black')
    axes[1].axvline(x=0, color='red', linestyle='--')
    axes[1].set_xlabel('误差 (kW)')
    axes[1].set_ylabel('频数')
    axes[1].set_title(f'物理单位误差分布\nRMSE={sqrt(np.mean(error_kw ** 2)):.4f} kW')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'{config.MODEL_TYPE} - 误差分布对比', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/2023_pred_error_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 7. 归一化残差图 (Residual Plot)
    plt.figure(figsize=(12, 6))
    plt.scatter(Y_pred_norm[sample_idx], error_norm[sample_idx], alpha=0.3, s=10)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
    plt.xlabel('预测值 (归一化)')
    plt.ylabel('残差 (真实值 - 预测值)')
    plt.title(f'{config.MODEL_TYPE} - 归一化残差图 (检查异方差性)')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2023_pred_residual_normalized.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ========== 【原有】其他特定区间可视化 ==========
    # ========== 【合并】雨天与晴天对比可视化 ==========
    # 雨天区间
    rainy_start, rainy_end = 900, 1950

    # 晴天区间（根据你的代码）
    i = 35
    clear_start = 250 + 288 * i
    clear_end = 420 + 288 * (i + 3)

    fig, axes = plt.subplots(1, 2, figsize=(20, 4))

    # 左图：雨天
    if len(Y_true) > rainy_end:
        axes[0].plot(Y_pred[rainy_start:rainy_end],
                     label='Predict',
                     color='#1f77b4',
                     linewidth=1.5)
        axes[0].plot(Y_true[rainy_start:rainy_end],
                     label='Real',
                     color='#ff7f0e',
                     linewidth=1.5,
                     alpha=0.8)
        axes[0].set_xlabel('Time', fontsize=20)
        axes[0].set_ylabel('Active Power', fontsize=20)
        axes[0].set_title('Rainy day', fontsize=24)
        axes[0].legend(loc='upper right', fontsize=9)
        axes[0].grid(True, alpha=0.3)

    # 右图：晴天
    if clear_end < len(Y_true):
        axes[1].plot(Y_pred[clear_start:clear_end],
                     label='Predict',
                     color='#1f77b4',
                     linewidth=1.5)
        axes[1].plot(Y_true[clear_start:clear_end],
                     label='Real',
                     color='#ff7f0e',
                     linewidth=1.5,
                     alpha=0.8)
        axes[1].set_xlabel('Time', fontsize=20)
        axes[1].set_ylabel('Active Power', fontsize=20)
        axes[1].set_title('Clear Weather', fontsize=24)
        axes[1].legend(loc='upper right', fontsize=9)
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/2023_pred_weather_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 雨天区间（900-1950）
    if len(Y_true) > 1950:
        plt.figure(figsize=(20, 6))
        plt.plot(Y_pred[900:1950], markersize=2, label='预测值', marker='o')
        plt.plot(Y_true[900:1950], markersize=2, label='真实值', marker='x')
        plt.xlabel('Time')
        plt.ylabel('Active Power (kW)')
        plt.title(f'{config.MODEL_TYPE} - 2023年雨天 (900-1950)')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{save_dir}/2023_pred_rainy.png', dpi=150, bbox_inches='tight')
        plt.show()

    # 误差时间线 (物理单位)
    plt.figure(figsize=(20, 6))
    plt.plot(error_kw[:5000], alpha=0.6, color='red', linewidth=0.8)
    plt.axhline(y=0, color='black', linestyle='--')
    plt.xlabel('时间步')
    plt.ylabel('误差 (kW)')
    plt.title(f'{config.MODEL_TYPE} - 2023年预测误差 (物理单位)')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/2023_pred_error_kw.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n{'=' * 40}")
    print(f"所有可视化保存到: {save_dir}/")
    print(f"归一化相关图表:")
    print(f"  - 2023_pred_overview_normalized.png")
    print(f"  - 2023_pred_scatter_normalized.png")
    print(f"  - 2023_pred_error_dist_normalized.png")
    print(f"  - 2023_pred_error_comparison.png")
    print(f"  - 2023_pred_residual_normalized.png")
    print(f"{'=' * 40}")


def main():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    print("=" * 60)
    print(f"{config.MODEL_TYPE} 模型 - 2023年全年预测")
    print("=" * 60)

    model = load_trained_model()

    print("\n预处理2023年数据...")
    data = preprocess_2023(config.DATA_2023_PATH, look_back=config.LOOK_BACK, visualize=False)

    # 修改：接收归一化数据
    Y_pred, Y_true, Y_pred_norm, Y_true_norm = predict_2023(model, data)

    # 传递归一化数据给可视化函数
    visualize_2023(Y_pred, Y_true, Y_pred_norm, Y_true_norm, data['power_max'])

    print(f"\n预测完成！所有结果在: {config.OUTPUT_DIR}/")


if __name__ == "__main__":
    main()