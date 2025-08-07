import pandas as pd
import chardet
file_folder_path = r"D:\Bysj\djangoProject\model\data"

# 清除CIC - IDS数据集中的脏数据，第一行特征名称和含有Nan、Infiniti等数据的行数
def clear_dirty_data(df):
    drop_list = df[(df[14] == "Nan") | (df[15] == "Infinity")].index.tolist()
    return drop_list

# 根据文件读取数据
def read_data(file):
    print("Loading raw data...{}".format(file))
    return pd.read_csv(file, header=None, low_memory=False)

# 按行合并多个Dataframe数据
def merge_data():
    file_names = [
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ]
    data_frames = []
    for file_name in file_names:
        file_path = f"{file_folder_path}/{file_name}"
        df = read_data(file_path)
        # 剔除第一行属性特征名称
        df = df.drop([0])
        data_frames.append(df)

    # 合并数据
    result = pd.concat(data_frames)
    dirty_rows = clear_dirty_data(result)
    result = result.drop(dirty_rows)
    return result

# 打印文件的分类以及数量
def print_data_class():
    file = f"{file_folder_path}/total_extend.csv"
    raw_data = read_data(file)
    last_column_index = raw_data.shape[1] - 1
    print(raw_data[last_column_index].value_counts())

# 将大的数据集根据标签特征分为10类，存储到lists集合中
def separate_data(raw_data):
    # dataframe数据转换为多维数组
    data_list = raw_data.values.tolist()
    temp_lists = [[] for _ in range(10)]

    # 得到raw_data的数据标签集合
    label_set = look_data(raw_data)
    # 将无序的数据标签集合转换为有序的list
    label_list = list(label_set)

    for i, row in enumerate(data_list):
        # 得到所属标签的索引号
        data_index = label_list.index(row[-1])
        temp_lists[data_index].append(row)
        if i % 5000 == 0:
            print(i)
    save_data(temp_lists, file_folder_path, label_list)
    return temp_lists

# 将lists分批保存到file文件路径下
def save_data(lists, file, label_list):
    for i, data in enumerate(lists):
        save = pd.DataFrame(data)
        file_name = f"{file}/{label_list[i]}.csv"
        save.to_csv(file_name, index=False, header=False)

# 查看数据标签信息
def look_data(raw_data):

    # 清除脏数据
    dirty_rows = clear_dirty_data(raw_data)
    raw_data = raw_data.drop(dirty_rows)
    last_column_index = raw_data.shape[1] - 1
    print(raw_data[last_column_index].value_counts())
    # 取出数据集标签部分
    labels = raw_data.iloc[:, last_column_index:]
    # 多维数组转为一维数组
    labels = labels.values.ravel()
    label_set = set(labels)
    print(label_set)
    return label_set

# lists存储着15类数据集，将数据集数量少的扩充到至少不少于5000条，然后存储起来。
def expend_data(lists, file_folder_path):
    total_list = []
    for i, data in enumerate(lists):
        while len(data) < 5000:
            data.extend(data)
        print(i)
        total_list.extend(data)
    label_set = look_data(pd.DataFrame(total_list))
    label_list = list(label_set)
    save_data(lists, file_folder_path, label_list)
    save = pd.DataFrame(total_list)
    file = f"{file_folder_path}/total_extend.csv"
    save.to_csv(file, index=False, header=False)

# 构建合并后的CSV文件
def build_total_csv():
    raw_data = merge_data()
    file = f"{file_folder_path}/total.csv"
    #将同类标签合并
    last_column_index = raw_data.shape[1] - 1
    raw_data[last_column_index] = raw_data[last_column_index].replace(['Web Attack � Brute Force', 'Web Attack � XSS', 'Web Attack � Sql Injection'],
                                        'Web Attack')

    raw_data[last_column_index] = raw_data[last_column_index].replace(
        ['DoS slowloris', 'DoS Slowhttptest', 'DoS Hulk', 'DoS GoldenEye',], 'DoS')
    raw_data.to_csv(file, index=False, header=False)

def show(file):
    raw_data = read_data(file)
    last_column_index = raw_data.shape[1] - 1
    return print(raw_data[last_column_index].value_counts())


def final_data(file):
    print("Loading raw data...{}".format(file))
    df1 = pd.read_csv("D:\Bysj\djangoProject\model\data/Friday-WorkingHours-Morning.pcap_ISCX.csv", header=None, low_memory=False)
    first_row = df1.iloc[0]
    df2=read_data(file)
    df2.columns=first_row
    df2 = df2.loc[:, ~df2.columns.duplicated()]
    print("1修改后列名")
    print(df2.columns)
    print(df2.shape[1])
    df3 = pd.read_csv("D:\Bysj\djangoProject\pacp\outfile/capture.pcap_Flow.csv", header=0, low_memory=False)
    remove_list = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Protocol', 'Timestamp']
    df3 = df3.drop(columns=[col for col in remove_list if col in df3.columns])
    print("2修改后列名")
    print(df3.columns)
    print(df3.shape[1])
    df2.columns=df3.columns
    print("修改后列名")
    print(df2.columns)
    csv_file_path =  f"{file_folder_path}/final2.csv"
    df2.to_csv(csv_file_path, index=False)
if __name__ == '__main__':
    # build_total_csv()
    # file = f"{file_folder_path}/total.csv"
    # raw_data = read_data(file)
    # lists = separate_data(raw_data)
    # expend_data(lists, file_folder_path)
    file = "D:\Bysj\djangoProject\model\data/total.csv"
    show(file)