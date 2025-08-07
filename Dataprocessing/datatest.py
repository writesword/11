import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.combine import SMOTEENN
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve
import matplotlib.pyplot as plt
import joblib
from sklearn.inspection import permutation_importance
from sklearn.preprocessing._encoders import OneHotEncoder

file_folder_path = r"D:\Bysj\djangoProject\model\data"


def RandomForesttraining(file_path, save_sign=None):
    # 读取数据
    df = pd.read_csv(file_path, header=0, low_memory=False)

    # 处理标签列
    last_col = df.iloc[:, -1].astype(str)
    le = LabelEncoder()
    df['Label'] = le.fit_transform(last_col)
    df = df.drop(columns=df.columns[-2])  # 删除倒数第二列

    # 处理无穷值和缺失值
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # 划分特征和标签
    X = df.drop(columns=['Label'])
    y = df['Label']
    feature_columns = X.columns.tolist()

    # 处理非数值特征（改进独热编码逻辑）
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    for col in non_numeric_cols:
        if not pd.api.types.is_numeric_dtype(X[col]):
            encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
            encoded_col = encoder.fit_transform(X[[col]])
            encoded_df = pd.DataFrame(encoded_col, columns=encoder.get_feature_names_out([col]))
            X = pd.concat([X.drop(columns=[col]), encoded_df], axis=1)

    # 分层划分训练集测试集（保持类别分布）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 混合采样处理不均衡数据（SMOTE+ENN清洗）
    # 混合采样处理不均衡数据（SMOTE+ENN清洗，修复参数传递）
    smote = SMOTE(sampling_strategy='minority', k_neighbors=5, random_state=42)  # 显式创建SMOTE实例
    sampler = SMOTEENN(smote=smote, sampling_strategy='all', random_state=42)  # 通过smote参数传递配置
    X_res, y_res = sampler.fit_resample(X_train, y_train)

    # 特征重要性筛选（保留前60%重要特征）
    base_clf = BalancedRandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    base_clf.fit(X_res, y_res)
    importances = base_clf.feature_importances_
    threshold = np.quantile(importances, 0.4)  # 过滤后40%不重要特征
    important_idx = importances >= threshold
    X_res = X_res.iloc[:, important_idx]
    X_test = X_test.iloc[:, important_idx]
    feature_columns = X_res.columns.tolist()

    # 标准化处理（仅对数值型特征）
    numeric_cols = X_res.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    X_res_scaled = scaler.fit_transform(X_res[numeric_cols])
    X_test_scaled = scaler.transform(X_test[numeric_cols])

    X_res_scaled = pd.DataFrame(X_res_scaled, columns=numeric_cols, index=X_res.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=numeric_cols, index=X_test.index)

    X_train_processed = pd.concat([X_res_scaled, X_res.drop(columns=numeric_cols)], axis=1)
    X_test_processed = pd.concat([X_test_scaled, X_test.drop(columns=numeric_cols)], axis=1)

    # 定义优化后的模型及参数网格
    clf = BalancedRandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        sampling_strategy='auto',
        replacement=True,
        class_weight='balanced_subsample'
    )

    # 网格搜索调优（重点优化类别权重和树参数）
    param_grid = {
        'n_estimators': [150, 200, 250],
        'max_depth': [None, 15, 25],
        'min_samples_split': [2, 5, 10],
        'class_weight': ['balanced', 'balanced_subsample']
    }

    from sklearn.model_selection import GridSearchCV
    grid_search = GridSearchCV(
        clf, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train_processed, y_res)
    best_clf = grid_search.best_estimator_

    # 预测与评估
    y_pred = best_clf.predict(X_test_processed)
    y_score = best_clf.predict_proba(X_test_processed)

    # 反编码标签
    y_test_original = le.inverse_transform(y_test)
    y_pred_original = le.inverse_transform(y_pred)

    # 多分类评估指标
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_pred, multi_class='ovr', average='weighted')

    print(f"Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f} | ROC-AUC: {roc_auc:.4f}")
    print("Classification Report:\n", classification_report(y_test_original, y_pred_original))

    # 绘制增强型混淆矩阵
    classes = le.classes_
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 9))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Balanced Dataset)')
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

    # 绘制精确率-召回率曲线（多分类）
    plt.figure(figsize=(12, 8))
    for i in range(len(classes)):
        precision, recall, _ = precision_recall_curve((y_test == i), y_score[:, i])
        plt.plot(recall, precision, label=f'{classes[i]} (AUC={roc_auc_score((y_test == i), y_score[:, i]):.2f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves for Imbalanced Classes')
    plt.legend(loc='best')
    plt.show()

    # 保存模型及相关对象
    if save_sign == 1:
        joblib.dump(best_clf, 'D:/Bysj/djangoProject/model/optimized_random_forest.pkl')
        joblib.dump(le, 'D:/Bysj/djangoProject/model/label_encoder.pkl')
        joblib.dump(scaler, 'D:/Bysj/djangoProject/model/scaler.pkl')
        joblib.dump(feature_columns, 'D:/Bysj/djangoProject/model/selected_feature_columns.pkl')


if __name__ == '__main__':
    file_path2 = r"D:\Bysj\djangoProject\model\data\final.csv"
    RandomForesttraining(file_path2, save_sign=0)