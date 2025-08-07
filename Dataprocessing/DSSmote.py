import numpy as np
from sklearn.neighbors import NearestNeighbors
from collections import Counter


class DSSMOTE:
    def __init__(self, k_neighbors=5, minority_percentage=0.3, target_ratio=0.15, random_state=None):
        """
        初始化DS-SMOTE类

        参数:
            k_neighbors: 计算最近邻时使用的邻居数量
            minority_percentage: 需要过采样的少数类比例（按类别数量计算）
            target_ratio: 过采样后少数类与多数类的比例
            random_state: 随机种子
        """
        self.k_neighbors = k_neighbors
        self.minority_percentage = minority_percentage  # 识别为少数类的比例
        self.target_ratio = target_ratio  # 目标比例（少数类样本数/多数类样本数）
        self.random_state = random_state

    def fit_resample(self, X, y):
        """对不平衡数据集执行DS-SMOTE过采样"""
        np.random.seed(self.random_state)

        # 统计类别分布
        classes, counts = np.unique(y, return_counts=True)
        n_classes = len(classes)

        # 如果只有一个类别或已经平衡，直接返回
        if n_classes <= 1 or np.std(counts) == 0:
            return X, y

        # 识别多数类和少数类
        majority_class = classes[np.argmax(counts)]
        majority_count = np.max(counts)

        # 计算需要过采样的少数类数量
        n_minority_classes = max(1, int(n_classes * self.minority_percentage))

        # 获取样本数最少的n_minority_classes个类别作为少数类
        minority_indices = np.argsort(counts)[:n_minority_classes]
        minority_classes = classes[minority_indices]

        # 初始化结果数组
        X_resampled = X.copy()
        y_resampled = y.copy()

        # 对每个少数类进行过采样
        for minority_class in minority_classes:
            # 获取当前少数类的样本
            X_min = X[y == minority_class]
            y_min = y[y == minority_class]

            # 计算需要生成的样本数量
            current_count = len(X_min)
            target_count = int(majority_count * self.target_ratio)
            N_syn = max(0, target_count - current_count)

            if N_syn <= 0:  # 如果已经达到目标比例，跳过
                continue

            # 计算每个少数类样本的局部稀疏度
            nn = NearestNeighbors(n_neighbors=self.k_neighbors + 1)
            nn.fit(X_min)
            distances, indices = nn.kneighbors(X_min)

            # 计算平均距离作为稀疏度指标
            avg_distances = np.mean(distances[:, 1:], axis=1)

            # 根据稀疏度计算选择概率
            weights = avg_distances
            probabilities = weights / np.sum(weights)

            # 生成合成样本
            synthetic_samples = []
            for _ in range(N_syn):
                # 按概率选择基础样本
                idx = np.random.choice(len(X_min), p=probabilities)
                x_i = X_min[idx]

                # 选择一个近邻样本
                nn_indices = indices[idx, 1:]
                nn_idx = np.random.choice(nn_indices)
                x_j = X_min[nn_idx]

                # 线性插值生成新样本
                lambda_val = np.random.uniform(0, 1)
                x_new = x_i + lambda_val * (x_j - x_i)
                synthetic_samples.append(x_new)

            # 合并原始数据和合成数据
            X_syn = np.array(synthetic_samples)
            y_syn = np.full((N_syn,), minority_class)

            X_resampled = np.vstack((X_resampled, X_syn))
            y_resampled = np.hstack((y_resampled, y_syn))

        return X_resampled, y_resampled


# 示例用法
if __name__ == "__main__":
    from sklearn.datasets import make_classification

    # 生成多类别不平衡数据集
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=2,
        n_redundant=10,
        n_classes=5,  # 5个类别
        weights=[0.6, 0.2, 0.1, 0.07, 0.03],  # 严重不平衡的类别分布
        random_state=42
    )

    print("原始数据集类别分布:", Counter(y))

    # 应用改进的DS-SMOTE过采样
    dssmote = DSSMOTE(
        k_neighbors=5,
        minority_percentage=0.3,  # 对最少的30%类别进行过采样
        target_ratio=0.25,  # 目标是使少数类样本数达到多数类的25%
        random_state=42
    )
    X_res, y_res = dssmote.fit_resample(X, y)

    print("过采样后数据集类别分布:", Counter(y_res))
