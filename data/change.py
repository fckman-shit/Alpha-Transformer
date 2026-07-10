import pandas as pd

def prepare_training_data(input_path: str, output_path: str):
    print(f"正在读取原始数据: {input_path} ...")
    # 读取原始数据集
    df = pd.read_csv(input_path)

    # 1. 格式化日期：将 'YYYY-MM-DD HH:MM:SS' 转换为 'YYYY-MM-DD'
    # 使用 pandas 的 datetime 访问器进行向量化处理
    df['日期'] = pd.to_datetime(df['日期']).dt.strftime('%Y-%m-%d')

    # 2. 格式化股票代码：确保作为整数存储
    # 这样可以严格匹配目标文件中的纯数字格式，避免模型读取出 Object 类型
    df['股票代码'] = df['股票代码'].astype(int)

    # 3. 数据排序（推荐）
    # 对于时序模型，确保同只股票的数据在时间轴上连续排列十分关键
    df = df.sort_values(by=['股票代码', '日期'])

    # 4. 导出为新的 CSV 文件，取消默认的索引列
    df.to_csv(output_path, index=False)
    print(f"数据处理完成！已成功导出为训练集: {output_path}")

if __name__ == "__main__":
    # 定义输入和输出文件名
    input_csv = "stock_data.csv"
    output_csv = "train.csv"
    
    prepare_training_data(input_csv, output_csv)