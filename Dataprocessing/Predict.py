import pandas as pd
import numpy as np
import joblib

import pandas as pd
import numpy as np
import joblib


def predict_with_model(packets, model, label_encoder, scaler, feature_columns):
    # 提取特征
    df = pd.read_csv(packets, header=0, low_memory=False)
    if df.empty:
        raise ValueError("读取的CSV文件为空，无法进行预测")

    # 去除列名中的前导和尾随空格
    df.columns = [col.strip() for col in df.columns]

    # 同样处理特征列名称（确保与训练时一致）
    feature_columns = [col.strip() for col in feature_columns]

    # 检查并处理特征列
    available_features = [col for col in feature_columns if col in df.columns]
    missing_features = [col for col in feature_columns if col not in df.columns]

    if missing_features:
        print(f"警告: 数据中缺少以下特征: {missing_features}")
        print(f"仅使用可用的 {len(available_features)}/{len(feature_columns)} 个特征进行预测")

    # 只保留模型训练时使用的特征列
    df = df[available_features]

    # 处理缺失的特征（添加缺失列并填充默认值）
    for feature in missing_features:
        df[feature] = 0  # 用0填充缺失特征

    # 确保列顺序与训练时一致
    df = df[feature_columns]

    # 处理无穷值和缺失值
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # 标准化特征
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    sc_X = scaler.transform(df[numeric_cols])
    sc_X_df = pd.DataFrame(sc_X, columns=numeric_cols)

    # 进行预测
    predictions = model.predict(sc_X_df)
    probabilities = model.predict_proba(sc_X_df)

    # 处理概率维度问题
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(1, -1)

    if probabilities.shape[1] == 2:
        # 二分类情况，取正类概率
        max_probabilities = probabilities[:, 1]
    else:
        # 多分类情况，取每行最大值
        max_probabilities = np.max(probabilities, axis=1)

    # 反编码预测结果
    decoded_predictions = label_encoder.inverse_transform(predictions)

    return decoded_predictions, max_probabilities


if __name__ == '__main__':
    model_path = 'D:/Bysj/djangoProject/model/stacking_model.pkl'
    label_encoder_path = 'D:/Bysj/djangoProject/model/label_encoder.pkl'
    scaler_path = 'D:/Bysj/djangoProject/model/scaler.pkl'
    feature_columns_path = 'D:/Bysj/djangoProject/model/feature_columns.pkl'

    # 确保路径中的反斜杠被正确转义
    data = "D:\Bysj\djangoProject\pacp/capture.pcap_Flow.csv"
    model = joblib.load(model_path)
    label_encoder = joblib.load(label_encoder_path)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(feature_columns_path)

    print("Features:", feature_columns)

    predictions, probabilities = predict_with_model(data, model, label_encoder, scaler, feature_columns)
    non_benign_indices = [i for i, pred in enumerate(predictions) if pred != "BENIGN"]
    if non_benign_indices:
        # 获取所有非BENIGN的预测和概率
        abnormal_predictions = [predictions[i] for i in non_benign_indices]
        abnormal_probs = [probabilities[i] for i in non_benign_indices]
        # 找到概率最高的异常
        max_prob_index = np.argmax(abnormal_probs)
        worst_attack_type = abnormal_predictions[max_prob_index]
        worst_probability = abnormal_probs[max_prob_index]
        print(worst_attack_type,worst_probability)