import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn import metrics
import matplotlib.pyplot as plt
import joblib
file_folder_path = r"D:\Bysj\djangoProject\model\data"
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
def RandomForesttraining(file_path, save_sign=None):
    # 读取数据，将第一行作为列名
    df = pd.read_csv(file_path, header=0, low_memory=False)
    # # 删除指定列
    # df = df.drop(df.columns[0], axis=0)
    # 处理标签列
    last_col = df.iloc[:, -1]
    last_col = last_col.astype(str)
    le = LabelEncoder()
    df['Label'] = le.fit_transform(last_col)
    # 删除倒数第二列
    df = df.drop(columns=df.columns[-2])
    print(df.head())
    # 处理无穷值和缺失值
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    # 划分特征和标签
    # 明确划分特征和标签
    X = df.drop(columns=['Label'])
    y = df['Label']
    feature_columns = X.columns.tolist()
    print(feature_columns)
    # 处理非数值类型的数据
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    for col in non_numeric_cols:
        try:
            # 尝试将列转换为数值类型
            X[col] = pd.to_numeric(X[col], errors='coerce')
        except ValueError:
            # 如果无法转换为数值类型，使用独热编码
            encoder = OneHotEncoder(sparse_output=False)
            encoded_col = encoder.fit_transform(X[[col]])
            encoded_df = pd.DataFrame(encoded_col, columns=encoder.get_feature_names_out([col]))
            X = pd.concat([X.drop(columns=[col]), encoded_df], axis=1)

    # 处理转换过程中产生的缺失值
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)
    # 划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # 标准化处理
    scaler = StandardScaler()
    numeric_cols = x_train.select_dtypes(include=['float64', 'int64']).columns
    non_numeric_cols = x_train.select_dtypes(exclude=['float64', 'int64']).columns

    sc_train_numeric = scaler.fit_transform(x_train[numeric_cols])
    sc_test_numeric = scaler.transform(x_test[numeric_cols])

    sc_traindf_numeric = pd.DataFrame(sc_train_numeric, columns=numeric_cols, index=x_train.index)
    sc_testdf_numeric = pd.DataFrame(sc_test_numeric, columns=numeric_cols, index=x_test.index)

    x_train = pd.concat([sc_traindf_numeric, x_train[non_numeric_cols]], axis=1)
    x_test = pd.concat([sc_testdf_numeric, x_test[non_numeric_cols]], axis=1)

    # 训练模型
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(x_train, y_train)

    # 预测和评估
    y_pred = clf.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    # 反编码标签
    y_test = le.inverse_transform(y_test)
    y_pred = le.inverse_transform(y_pred)

    # 输出混淆矩阵和分类报告
    confusion_matrix_result = confusion_matrix(y_test, y_pred)
    classification = classification_report(y_test, y_pred)
    print("Classification report:" "\n", classification)

    # 保存模型和相关参数
    if save_sign == 1:
        joblib.dump(clf, 'D:/Bysj/djangoProject/model/random_forest_model.pkl')
        joblib.dump(le, 'D:/Bysj/djangoProject/model/label_encoder.pkl')
        joblib.dump(scaler, 'D:/Bysj/djangoProject/model/scaler.pkl')
        joblib.dump(feature_columns, 'D:/Bysj/djangoProject/model/feature_columns.pkl')

    # 绘制混淆矩阵
    classes = np.unique(y_test)
    plt.figure(figsize=(10, 7))
    plt.imshow(confusion_matrix_result, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = confusion_matrix_result.max() / 2.
    for i in range(confusion_matrix_result.shape[0]):
        for j in range(confusion_matrix_result.shape[1]):
            plt.text(j, i, format(confusion_matrix_result[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if confusion_matrix_result[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()



if __name__ == '__main__':
    # file_path1=r"D:\mpyhton\res\total_extend.csv"
    # dataproc(file_path1)
    file_path2=r"D:\Bysj\djangoProject\model\data\final.csv"
    RandomForesttraining(file_path2,0)
