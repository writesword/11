import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
import numpy as np
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import StackingClassifier
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb
from DSSmote import DSSMOTE  # 导入 DSSMOTE 类

file_folder_path = r"D:\Bysj\djangoProject\model\data"


def Stackingtraining(file_path, save_sign=None):
    # 读取数据，将第一行作为列名
    df = pd.read_csv(file_path, header=0, low_memory=False)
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

    # 加载保存的前50个特征
    top_50_features = joblib.load('D:\Bysj\djangoProject\model/top_features.pkl')
    print("使用的前50个重要特征：", top_50_features)
    # 选择前50个特征
    available_features = [f for f in top_50_features if f in X.columns]
    X = X[available_features]

    # 划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # 保存索引信息，以便之后恢复
    train_index = x_train.index

    # 将DataFrame转换为NumPy数组用于DSSMOTE处理
    x_train_array = x_train.values
    y_train_array = y_train.values

    # 使用 DSSMOTE 平衡数据集
    dssmote = DSSMOTE(k_neighbors=5, random_state=42)
    x_res_array, y_res_array = dssmote.fit_resample(x_train_array, y_train_array)

    # 将结果转换回DataFrame并恢复原始列名和索引
    x_res = pd.DataFrame(x_res_array, columns=x_train.columns)
    # 新生成的样本没有原始索引，我们使用递增整数索引
    new_samples_count = len(x_res) - len(x_train)
    new_indices = range(len(train_index), len(train_index) + new_samples_count)
    x_res.index = list(train_index) + list(new_indices)
    y_res = pd.Series(y_res_array, index=x_res.index)

    # 标准化处理
    scaler = StandardScaler()
    numeric_cols = x_res.select_dtypes(include=['float64', 'int64']).columns
    non_numeric_cols = x_res.select_dtypes(exclude=['float64', 'int64']).columns

    sc_train_numeric = scaler.fit_transform(x_res[numeric_cols])
    sc_test_numeric = scaler.transform(x_test[numeric_cols])

    sc_traindf_numeric = pd.DataFrame(sc_train_numeric, columns=numeric_cols, index=x_res.index)
    sc_testdf_numeric = pd.DataFrame(sc_test_numeric, columns=numeric_cols, index=x_test.index)

    x_train_processed = pd.concat([sc_traindf_numeric, x_res[non_numeric_cols]], axis=1)
    x_test_processed = pd.concat([sc_testdf_numeric, x_test[non_numeric_cols]], axis=1)

    # 计算类别权重
    class_counts = np.bincount(y_res)
    total_samples = len(y_res)
    num_classes = len(class_counts)
    class_weights = {i: total_samples / (num_classes * count) for i, count in enumerate(class_counts)}

    # 定义优化后的基模型
    estimators = [
        ('rf', RandomForestClassifier(
            n_estimators=100,
            criterion='gini',
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            min_weight_fraction_leaf=0.0,
            max_features='sqrt',
            max_leaf_nodes=None,
            min_impurity_decrease=0.0,
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=42,
            class_weight=class_weights
        )),
        ('xgboost', xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=10,
            min_child_weight=1,
            gamma=0,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=len(np.unique(y_res)),
            eval_metric='mlogloss',
            scale_pos_weight=class_weights,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=10
        )),
        ('knn', KNeighborsClassifier(
            n_neighbors=9,
            weights='distance',
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski',
            n_jobs=-1
        ))
    ]

    # 定义Stacking分类器，使用优化后的逻辑回归作为最终估计器
    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            penalty='l2',
            C=1.0,
            solver='saga',
            max_iter=1000,
            multi_class='multinomial',
            random_state=42,
            n_jobs=-1,
            class_weight=class_weights,
            l1_ratio=None
        )
    )

    # 进行交叉验证
    cv_scores = cross_val_score(stacking_clf, x_train_processed, y_res, cv=5)
    print(f"交叉验证平均准确率: {cv_scores.mean():.4f}")

    # 训练 Stacking 模型
    stacking_clf.fit(x_train_processed, y_res)

    # 预测和评估
    y_pred = stacking_clf.predict(x_test_processed)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"测试集准确率: {accuracy:.4f}")

    # 反编码标签
    y_test = le.inverse_transform(y_test)
    y_pred = le.inverse_transform(y_pred)

    # 输出混淆矩阵和分类报告
    confusion_matrix_result = confusion_matrix(y_test, y_pred)
    classification = classification_report(y_test, y_pred)
    print("Classification report:" "\n", classification)

    # 保存模型和相关参数
    if save_sign == 1:
        joblib.dump(stacking_clf, 'D:/Bysj/djangoProject/model/stacking_model.pkl')
        joblib.dump(le, 'D:/Bysj/djangoProject/model/label_encoder.pkl')
        joblib.dump(scaler, 'D:/Bysj/djangoProject/model/scaler.pkl')
        joblib.dump(available_features, 'D:/Bysj/djangoProject/model/feature_columns.pkl')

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

def find_top_50_features(file_path):
    # 读取数据，将第一行作为列名
    df = pd.read_csv(file_path, header=0, low_memory=False)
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
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=42)

    # 训练随机森林模型
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(x_train, y_train)

    # 获取特征重要性
    feature_importances = rf.feature_importances_
    feature_names = x_train.columns

    # 创建一个DataFrame来存储特征名和重要性
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importances
    })

    # 按重要性排序并选择前50个特征
    top_50_features = feature_importance_df.sort_values(by='importance', ascending=False).head(50)['feature'].tolist()

    # 保存前50个特征
    joblib.dump(top_50_features, 'D:/Bysj/djangoProject/model/top_features.pkl')
    print("前50个重要特征已保存到 D:/Bysj/djangoProject/model/top_features.pkl")

    return top_50_features

if __name__ == '__main__':
    file_path2 = r"D:\Bysj\djangoProject\model\data/final2.csv"
    Stackingtraining(file_path2, 0)