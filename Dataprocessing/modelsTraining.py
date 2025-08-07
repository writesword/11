import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import gc  # 垃圾回收模块
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve
import matplotlib.pyplot as plt
import joblib
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
import lightgbm as lgb
import xgboost as xgb
import os

from DSSmote import DSSMOTE  # 引入 DSSMOTE 类
from imblearn.over_sampling import SMOTE  # 引入标准 SMOTE 类

# 模型配置
MODEL_CONFIG = {
    'knn': {
        'class': KNeighborsClassifier,
        'params': {'n_neighbors': [5], 'weights': ['uniform', 'distance']}
    },
    'decision_tree': {
        'class': DecisionTreeClassifier,
        'params': {'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]}
    },
    'random_forest': {
        'class': BalancedRandomForestClassifier,
        'params': {'n_estimators': [100], 'max_depth': [None, 10]},
        'n_job': -1
    },
    'svm': {
        'class': SVC,
        'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf'], 'probability': [True]}
    },
    'naive_bayes': {
        'class': GaussianNB,
        'params': {'var_smoothing': [1e-9, 1e-8, 1e-7]}
    },
    'lightgbm': {
        'class': lgb.LGBMClassifier,
        'params': {'n_estimators': [100, 200], 'max_depth': [-1, 10, 20], 'learning_rate': [0.01, 0.1]}
    },
    'xgboost': {
        'class': xgb.XGBClassifier,
        'params': {'n_estimators': [100], 'max_depth': [None, 10], 'learning_rate': [0.01]}
    }
}


def select_top_features(X, y, n_features=50):
    rf = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_features = X.columns[indices[:n_features]]
    return top_features


def save_top_features(top_features, file_path='D:/Bysj/djangoProject/model/top_features.pkl'):
    joblib.dump(top_features, file_path)
    print(f"Top features saved to {file_path}")


def load_top_features(file_path='D:/Bysj/djangoProject/model/top_features.pkl'):
    if os.path.exists(file_path):
        top_features = joblib.load(file_path)
        print(f"Top features loaded from {file_path}")
        return top_features
    return None


def model_training(file_path, model_type='random_forest', save_sign=None, force_recompute=False):
    # 读取数据
    df = pd.read_csv(file_path, header=0, low_memory=False)

    # 处理标签列
    last_col = df.iloc[:, -1].astype(str)
    le = LabelEncoder()
    df['Label'] = le.fit_transform(last_col)
    df = df.drop(columns=df.columns[-2])  # 删除倒数第二列

    # 处理无穷值和缺失值，使用中位数填充
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    # 划分特征和标签
    X = df.drop(columns=['Label'])
    y = df['Label']

    # 处理非数值特征
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    if len(non_numeric_cols) > 0:
        encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        encoded_cols = encoder.fit_transform(X[non_numeric_cols])
        encoded_df = pd.DataFrame(encoded_cols, columns=encoder.get_feature_names_out(non_numeric_cols))
        X = pd.concat([X.drop(columns=non_numeric_cols), encoded_df], axis=1)

    # 分层划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 加载或计算前50个重要特征
    top_features_file = 'D:/Bysj/djangoProject/model/top_features.pkl'
    top_features = load_top_features(top_features_file)
    if top_features is None or force_recompute:
        top_features = select_top_features(X_train, y_train, n_features=50)
        save_top_features(top_features, top_features_file)
    X_train = X_train[top_features]
    X_test = X_test[top_features]

    # 对所有模型类型都进行标准化处理
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # 使用 DSSMOTE 进行过采样
    dssmote = DSSMOTE(k_neighbors=5, random_state=42)
    X_train_resampled, y_train_resampled = dssmote.fit_resample(X_train_scaled.values, y_train.values)
    X_train_resampled = pd.DataFrame(X_train_resampled, columns=top_features)
    y_train_resampled = pd.Series(y_train_resampled)

    # 初始化模型和参数网格
    model_config = MODEL_CONFIG[model_type]
    model_class = model_config['class']
    param_grid = model_config['params']

    # 代价敏感学习（仅对支持的模型应用）
    class_weights = dict(pd.Series(y_train_resampled).value_counts(normalize=True))
    for key in class_weights:
        class_weights[key] = 1 / class_weights[key]

    if model_type in ['random_forest', 'decision_tree', 'svm']:
        model = model_class(random_state=42, class_weight=class_weights)
    elif model_type in ['lightgbm', 'xgboost']:
        model = model_class(random_state=42)
    else:
        model = model_class()

    # 网格搜索调优
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1_weighted', n_jobs=1, verbose=1)
    grid_search.fit(X_train_resampled, y_train_resampled)
    best_model = grid_search.best_estimator_

    # 预测与评估
    y_pred = best_model.predict(X_test_scaled)
    y_score = best_model.predict_proba(X_test_scaled) if hasattr(best_model, 'predict_proba') else None

    # 评估指标
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_score, multi_class='ovr', average='weighted') if y_score is not None else None

    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f}" +
          (f" | ROC-AUC: {roc_auc:.4f}" if roc_auc else ""))
    print("Classification Report:\n", classification_report(y_test, y_pred, digits=3))

    # 可视化
    plot_confusion_matrix(y_test, y_pred, le.classes_)
    if y_score is not None:
        plot_precision_recall_curve(y_test, y_score, le.classes_)

    # 保存模型
    if save_sign:
        save_model(best_model, le, top_features, scaler)


def model_training_random_forest_with_smote(file_path, smote=1, save_sign=None, force_recompute=False,
                                            sample_frac=0.1, n_estimators=100):
    """
    使用随机森林模型进行训练，优化内存使用

    参数:
        file_path: 数据文件路径
        smote: 过采样策略选择
               0 - 不使用过采样
               1 - 使用标准SMOTE过采样
               2 - 使用DSSMOTE过采样
        save_sign: 是否保存模型
        force_recompute: 是否强制重新计算特征重要性
        sample_frac: 数据集采样比例，默认10%
        n_estimators: 树的数量，默认100
    """
    # 减小采样比例
    df = pd.read_csv(file_path, header=0, low_memory=False)
    df = df.sample(frac=sample_frac, random_state=42)
    print(f"使用数据集的 {sample_frac * 100}% 进行训练，共 {len(df)} 条记录")

    # 立即处理标签列，避免数据复制
    last_col = df.iloc[:, -1].astype(str)
    le = LabelEncoder()
    df['Label'] = le.fit_transform(last_col)
    df.drop(columns=df.columns[-2], inplace=True)  # 原地删除列

    # 处理无穷值和缺失值
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    # 划分特征和标签
    X = df.drop(columns=['Label'])
    y = df['Label']

    # 删除原始数据框以释放内存
    del df
    gc.collect()  # 强制垃圾回收

    # 处理非数值特征
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    if len(non_numeric_cols) > 0:
        print(f"正在处理 {len(non_numeric_cols)} 个非数值特征...")
        # 使用稀疏矩阵进行OneHot编码
        encoder = OneHotEncoder(sparse_output=True, drop='first', handle_unknown='ignore')
        encoded_cols = encoder.fit_transform(X[non_numeric_cols])

        # 创建稀疏DataFrame
        from scipy.sparse import hstack
        X_numeric = X.drop(columns=non_numeric_cols)

        # 仅当有数值列时才合并
        if not X_numeric.empty:
            # 转换数值列为numpy数组以减小内存占用
            X_numeric_array = X_numeric.values
            # 合并数值特征和编码后的非数值特征
            X_sparse = hstack([X_numeric_array, encoded_cols])
            feature_names = list(X_numeric.columns) + list(encoder.get_feature_names_out(non_numeric_cols))
        else:
            X_sparse = encoded_cols
            feature_names = list(encoder.get_feature_names_out(non_numeric_cols))

        # 删除中间数据
        del X, X_numeric, encoded_cols
        gc.collect()

        # 转回DataFrame（仅用于特征选择）
        X = pd.DataFrame.sparse.from_spmatrix(X_sparse, columns=feature_names)
    else:
        # 仅数值特征
        X = X.copy()  # 确保有一个副本可以安全修改

    # 分层划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 删除完整数据集以释放内存
    del X, y
    gc.collect()

    # 加载或计算前50个重要特征
    top_features_file = 'D:/Bysj/djangoProject/model/top_features.pkl'
    top_features = load_top_features(top_features_file)
    if top_features is None or force_recompute:
        print("计算特征重要性...")
        # 使用较小的样本计算特征重要性
        sample_idx = np.random.choice(len(X_train), min(10000, len(X_train)), replace=False)
        X_sample = X_train.iloc[sample_idx]
        y_sample = y_train.iloc[sample_idx]

        top_features = select_top_features(X_sample, y_sample, n_features=50)
        save_top_features(top_features, top_features_file)

        # 删除样本数据
        del X_sample, y_sample
        gc.collect()

    # 只保留重要特征
    X_train = X_train[top_features]
    X_test = X_test[top_features]

    # 标准化处理
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转换回DataFrame（仅用于SMOTE，后续会删除）
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=top_features)

    # 根据smote参数选择不同的过采样策略
    if smote == 0:
        print("不使用过采样策略")
        X_train_resampled, y_train_resampled = X_train_scaled_df, y_train
    elif smote == 1:
        print("使用标准SMOTE过采样策略")
        smote_obj = SMOTE(k_neighbors=5, random_state=42)
        X_train_resampled, y_train_resampled = smote_obj.fit_resample(X_train_scaled, y_train.values)
    elif smote == 2:
        print("使用DSSMOTE过采样策略")
        dssmote = DSSMOTE(k_neighbors=5, random_state=42)
        X_train_resampled, y_train_resampled = dssmote.fit_resample(X_train_scaled, y_train.values)
    else:
        raise ValueError("smote参数必须是0, 1或2")

    # 删除不需要的DataFrame
    del X_train_scaled_df
    gc.collect()

    # 代价敏感学习
    class_counts = np.bincount(y_train_resampled)
    class_weights = {i: len(y_train_resampled) / (len(class_counts) * count)
                     for i, count in enumerate(class_counts) if count > 0}

    # 使用普通RandomForestClassifier替代BalancedRandomForestClassifier
    print(f"使用 {n_estimators} 棵树训练随机森林模型...")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        random_state=42,
        class_weight=class_weights,
        n_jobs=-1
    )

    # 训练模型
    model.fit(X_train_resampled, y_train_resampled)

    # 预测与评估
    y_pred = model.predict(X_test_scaled)
    y_score = model.predict_proba(X_test_scaled)

    # 评估指标
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_score, multi_class='ovr', average='weighted')

    print(f"模型参数: n_estimators={n_estimators}, max_depth=None")
    print(f"Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f} | ROC-AUC: {roc_auc:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred, digits=3))

    # 可视化
    plot_confusion_matrix(y_test, y_pred, le.classes_)
    plot_precision_recall_curve(y_test, y_score, le.classes_)

    # 保存模型
    if save_sign:
        save_model(model, le, top_features, scaler)

    return model, f1_macro, f1_weighted, roc_auc


def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 9))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f'{cm[i, j]:d}\n({cm[i, j] / cm[i].sum():.2%})',
                     horizontalalignment='center',
                     color='white' if cm[i, j] > thresh else 'black',
                     fontsize=10)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_precision_recall_curve(y_true, y_score, classes):
    plt.figure(figsize=(12, 8))
    for i in range(len(classes)):
        precision, recall, _ = precision_recall_curve((y_true == i), y_score[:, i])
        auc_score = roc_auc_score((y_true == i), y_score[:, i])
        plt.plot(recall, precision, label=f'{classes[i]} (AUC={auc_score:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(loc='best')
    plt.show()


def save_model(model, label_encoder, feature_columns, scaler):
    joblib.dump(model, 'D:/Bysj/djangoProject/model/stacking_model.pkl')
    joblib.dump(label_encoder, 'D:/Bysj/djangoProject/model/label_encoder.pkl')
    joblib.dump(scaler, 'D:/Bysj/djangoProject/model/scaler.pkl')
    joblib.dump(feature_columns, 'D:/Bysj/djangoProject/model/feature_columns.pkl')
    print("Model artifacts saved successfully.")


if __name__ == '__main__':
    file_path = r"D:\Bysj\djangoProject\model\data\final2.csv"

    # 使用标准SMOTE
    model_training_random_forest_with_smote(file_path, smote=1, save_sign=0, force_recompute=False)
    # 使用DSSMOTE
    model_training_random_forest_with_smote(file_path, smote=2, save_sign=0, force_recompute=False)
    #
    # # 不使用过采样
    #
    # model_training_random_forest_with_smote(file_path, smote=0, save_sign=0, force_recompute=False)
