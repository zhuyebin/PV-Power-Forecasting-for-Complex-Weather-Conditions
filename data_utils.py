"""
数据处理工具 - 包含数据探索可视化
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import config

"""加载并清洗2022年数据"""
"""
def load_2022_data(file_path):
   
    data = pd.read_csv(file_path, encoding='utf-8', usecols=range(10))

    column_mapping = {
        'timestamp': '时间戳',
        'DKA_WeatherStation_Weather_Temperature_Celsius': '温度',
        'DKA_WeatherStation_Weather_Relative_Humidity': '相对湿度',
        'DKA_WeatherStation_Global_Horizontal_Radiation': '水平辐照度',
        'DKA_WeatherStation_Diffuse_Horizontal_Radiation': '水平散射辐照度',
        'DKA_WeatherStation_Wind_Direction': '风向',
        'DKA_WeatherStation_Weather_Daily_Rainfall': '降雨量',
        'DKA_WeatherStation_Radiation_Global_Tilted': '倾斜辐照度',
        'DKA_WeatherStation_Radiation_Diffuse_Tilted': '倾斜散射辐照度',
        'DKA_MasterMeter1_Active_Power': '功率'
    }
    data.rename(columns=column_mapping, inplace=True)
    data = data.iloc[:-288]

    return data
"""

def load_2022_data(file_path):
    """加载2022年数据"""
    data = pd.read_csv(file_path)
    return data[['时间戳', '温度', '相对湿度', '水平辐照度', '水平散射辐照度',
                 '风向', '降雨量', '倾斜辐照度', '倾斜散射辐照度',
                 '每日降雨量总和', '是否雨天', '功率']]

def load_2023_data(file_path):
    """加载2023年数据"""
    data = pd.read_csv(file_path)
    return data[['时间戳', '温度', '相对湿度', '水平辐照度', '水平散射辐照度',
                 '风向', '降雨量', '倾斜辐照度', '倾斜散射辐照度',
                 '每日降雨量总和', '是否雨天', '功率']]


def fill_missing(data):
    """填充缺失值"""
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        for i in data[data[col].isnull()].index:
            start, end = max(i-10, 0), min(i+11, len(data))
            valid = data.loc[start:end, col].dropna()
            if not valid.empty:
                data.loc[i, col] = valid.mean()
    return data


def feature_engineering(data, threshold_power=2, threshold_rain=1):
    """特征工程"""
    data['功率'] = data['功率'].where(data['功率'] >= threshold_power, 0)
    data['时间戳'] = pd.to_datetime(data['时间戳'])
    data['日'] = data['时间戳'].dt.date

    daily_rain = data.groupby('日')['降雨量'].sum().reset_index()
    daily_rain['是否雨天'] = (daily_rain['降雨量'] > threshold_rain).astype(int)

    data['每日降雨量总和'] = data['日'].map(daily_rain.set_index('日')['降雨量'])
    data['是否雨天'] = data['日'].map(daily_rain.set_index('日')['是否雨天'])

    return data


def visualize_data_exploration(data, save_prefix='2022'):
    """
    数据探索可视化 - 保存到模型专属目录
    """
    plt.rcParams['font.sans-serif'] = [config.FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    # 构建保存路径
    save_dir = config.FIGURES_DIR

    print(f"\n生成数据探索可视化（{save_prefix}）...")
    print(f"保存到: {save_dir}/")

    # 1. 功率时间序列（1000-2000行）
    plt.figure(figsize=(15, 5))
    plt.plot(data['时间戳'][1000:2000], data['功率'][1000:2000], label='功率')
    plt.xlabel('日期')
    plt.ylabel('功率')
    plt.title('随时间功率变化（1000-2000行）')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{save_dir}/{save_prefix}_power_1000_2000.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 2. 功率时间序列（1000-5000行）
    plt.figure(figsize=(15, 5))
    plt.plot(data['时间戳'][1000:5000], data['功率'][1000:5000], label='功率')
    plt.xlabel('日期')
    plt.ylabel('功率')
    plt.title('随时间功率变化（1000-5000行）')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{save_dir}/{save_prefix}_power_1000_5000.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 3. 单日功率曲线（0-288行，带小时标注）
    plt.figure(figsize=(15, 5))
    plt.plot(data['时间戳'][0:288], data['功率'][0:288], label='功率')
    plt.xlabel('日期')
    plt.ylabel('功率')
    plt.title('单日功率变化（带小时标注）')
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.gcf().autofmt_xdate()
    plt.legend()
    plt.grid(True)

    for i in range(0, 288, 6):
        time = data['时间戳'].iloc[i]
        power = data['功率'].iloc[i]
        plt.annotate(f'{power:.2f}', xy=(time, power), xytext=(0, 5),
                     textcoords='offset points', ha='center', fontsize=7)

    plt.savefig(f'{save_dir}/{save_prefix}_daily_profile.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 4. 相关性热力图
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    correlation_matrix = data[numeric_cols].corr()

    print(f"\n{save_prefix}年各特征与功率的相关系数：")
    print(correlation_matrix['功率'].sort_values(ascending=False))

    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, vmax=1, square=True,
                cmap="coolwarm", fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title(f'{save_prefix}年特征相关性热力图')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{save_prefix}_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"数据探索可视化完成：{save_dir}/{save_prefix}_*.png")


def get_feature_columns():
    return ['温度', '相对湿度', '水平辐照度', '水平散射辐照度', '风向',
            '降雨量', '倾斜辐照度', '倾斜散射辐照度',
            '每日降雨量总和', '是否雨天', '功率']


def create_dataset(dataset, look_back=config.LOOK_BACK):
    """创建时间序列数据集"""
    X, Y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back+1:i+1, :-1])
        Y.append(dataset[i, -1])
    return np.array(X), np.array(Y)


def preprocess_2022(file_path, train_ratio=0.7, val_ratio=0.12, look_back=24, visualize=True):
    """预处理2022年数据"""
    data = load_2022_data(file_path)
    data = fill_missing(data)
    data = feature_engineering(data)

    if visualize:
        visualize_data_exploration(data, save_prefix='2022')

    features = get_feature_columns()
    data_np = data[features].values.astype('float32')

    scaler = MinMaxScaler()
    data_norm = scaler.fit_transform(data_np)

    power_idx = features.index('功率')
    power_min = data_np[:, power_idx].min()
    power_max = data_np[:, power_idx].max()

    X, Y = create_dataset(data_norm, look_back)

    n = len(X)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)

    return {
        'X_train': X[:train_n], 'Y_train': Y[:train_n],
        'X_val': X[train_n:train_n+val_n], 'Y_val': Y[train_n:train_n+val_n],
        'X_test': X[train_n+val_n:], 'Y_test': Y[train_n+val_n:],
        'scaler': scaler,
        'power_min': power_min, 'power_max': power_max,
        'raw_data': data
    }


def preprocess_2023(file_path, look_back=24, visualize=True):
    """预处理2023年数据"""
    data = load_2023_data(file_path)
    data = fill_missing(data)
    data = feature_engineering(data)

    if visualize:
        visualize_data_exploration(data, save_prefix='2023')

    features = get_feature_columns()
    data_np = data[features].values.astype('float32')

    scaler = MinMaxScaler()
    data_norm = scaler.fit_transform(data_np)

    power_idx = features.index('功率')
    power_min = data_np[:, power_idx].min()
    power_max = data_np[:, power_idx].max()

    X, Y = create_dataset(data_norm, look_back)

    return {
        'X': X, 'Y': Y,
        'power_min': power_min, 'power_max': power_max,
        'raw_data': data
    }