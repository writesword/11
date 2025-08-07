import numpy as np
from collections import defaultdict
from scapy.all import *
from scapy.layers.inet import IP, TCP, UDP
from typing import Dict, List, Tuple

# 特征列表
FEATURES = [
    ' Destination Port', ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets',
    'Total Length of Fwd Packets', ' Total Length of Bwd Packets', ' Fwd Packet Length Max',
    ' Fwd Packet Length Min', ' Fwd Packet Length Mean', ' Fwd Packet Length Std',
    'Bwd Packet Length Max', ' Bwd Packet Length Min', ' Bwd Packet Length Mean',
    ' Bwd Packet Length Std', 'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean',
    ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min', 'Fwd IAT Total', ' Fwd IAT Mean',
    ' Fwd IAT Std', ' Fwd IAT Max', ' Fwd IAT Min', 'Bwd IAT Total', ' Bwd IAT Mean',
    ' Bwd IAT Std', ' Bwd IAT Max', ' Bwd IAT Min', 'Fwd PSH Flags', ' Bwd PSH Flags',
    ' Fwd URG Flags', ' Bwd URG Flags', ' Fwd Header Length', ' Bwd Header Length',
    'Fwd Packets/s', ' Bwd Packets/s', ' Min Packet Length', ' Max Packet Length',
    ' Packet Length Mean', ' Packet Length Std', ' Packet Length Variance',
    'FIN Flag Count', ' SYN Flag Count', ' RST Flag Count', ' PSH Flag Count',
    ' ACK Flag Count', ' URG Flag Count', ' CWR Flag Count', ' ECE Flag Count',
    ' Down/Up Ratio', ' Average Packet Size', ' Avg Fwd Segment Size',
    ' Avg Bwd Segment Size', 'Fwd Avg Bytes/Bulk',
    ' Fwd Avg Packets/Bulk', ' Fwd Avg Bulk Rate', ' Bwd Avg Bytes/Bulk',
    ' Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets',
    ' Subflow Fwd Bytes', ' Subflow Bwd Packets', ' Subflow Bwd Bytes',
    'Init_Win_bytes_forward', ' Init_Win_bytes_backward', ' act_data_pkt_fwd',
    ' min_seg_size_forward', 'Active Mean', ' Active Std', ' Active Max',
    ' Active Min', 'Idle Mean', ' Idle Std', ' Idle Max', ' Idle Min'
]

# 无法直接计算的特征标记
UNSUPPORTED_FEATURES = [
    'Fwd Avg Bytes/Bulk', ' Fwd Avg Packets/Bulk', ' Fwd Avg Bulk Rate',
    ' Bwd Avg Bytes/Bulk', ' Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
    'Subflow Fwd Packets', ' Subflow Fwd Bytes', ' Subflow Bwd Packets',
    ' Subflow Bwd Bytes', 'Init_Win_bytes_forward', ' Init_Win_bytes_backward',
    ' act_data_pkt_fwd', ' min_seg_size_forward', 'Active Mean',
    ' Active Std', ' Active Max', ' Active Min', 'Idle Mean',
    ' Idle Std', ' Idle Max', ' Idle Min'
]


def extract_features(packets: List[Packet]) -> Dict[str, float]:
    """严格对齐特征顺序的流量特征提取实现"""

    # 初始化特征字典（值为NaN表示待计算）
    features = {f: np.nan for f in FEATURES}

    # 空包处理
    if not packets:
        valid_features = [f for f in FEATURES if f not in UNSUPPORTED_FEATURES]
        return {k: 0.0 for k in valid_features}

    # === 基础信息提取 ===
    first_pkt = packets[0]
    last_pkt = packets[-1]
    flow_duration = (last_pkt.time - first_pkt.time) * 1e6  # 微秒

    # 协议信息
    src_ip = first_pkt[IP].src if IP in first_pkt else ""
    dst_ip = first_pkt[IP].dst if IP in first_pkt else ""

    # === 数据结构初始化 ===
    flow_stats = {
        "forward": {
            "packets": [], "times": [], "lengths": [],
            "flags": [], "headers": [], "window": None
        },
        "backward": {
            "packets": [], "times": [], "lengths": [],
            "flags": [], "headers": [], "window": None
        }
    }

    all_flags = []
    bulk_stats = {"forward": {}, "backward": {}}

    # === 数据包处理 ===
    for pkt in packets:
        if IP not in pkt:
            continue

        # 确定流方向
        direction = "forward" if pkt[IP].src == src_ip else "backward"
        stats = flow_stats[direction]

        # 时间戳处理（相对第一个包）
        pkt_time = pkt.time - first_pkt.time

        # 包长度计算（排除IP头）
        ip_header_len = (pkt[IP].ihl * 4) if IP in pkt else 0
        pkt_length = len(pkt) - ip_header_len

        # TCP特征
        tcp_flags = 0
        tcp_header_len = 0
        if TCP in pkt:
            tcp_flags = pkt[TCP].flags
            tcp_header_len = (pkt[TCP].dataoff * 4)
            # 记录初始窗口大小
            if stats["window"] is None:
                stats["window"] = pkt[TCP].window

        # 存储数据
        stats["packets"].append(pkt)
        stats["times"].append(pkt_time)
        stats["lengths"].append(pkt_length)
        stats["flags"].append(tcp_flags)
        stats["headers"].append(tcp_header_len)
        all_flags.append(tcp_flags)

    # === 特征计算 ===
    def calc_stats(data: list, is_time=False) -> dict:
        """通用统计计算"""
        if not data:
            return {"total": 0, "mean": 0, "std": 0, "max": 0, "min": 0}
        arr = np.array(data)
        return {
            "total": np.sum(arr),
            "mean": np.mean(arr),
            "std": np.std(arr, ddof=1),
            "max": np.max(arr),
            "min": np.min(arr)
        }

    # 各方向统计
    for dir in ["forward", "backward"]:
        stats = flow_stats[dir]
        # 包长度统计
        len_stats = calc_stats(stats["lengths"])
        features[f' {dir.capitalize()} Packet Length Max'] = len_stats["max"]
        features[f' {dir.capitalize()} Packet Length Min'] = len_stats["min"]
        features[f' {dir.capitalize()} Packet Length Mean'] = len_stats["mean"]
        features[f' {dir.capitalize()} Packet Length Std'] = len_stats["std"]

        # IAT统计
        times = stats["times"]
        if len(times) >= 2:
            iats = np.diff(times) * 1e6  # 转微秒
            iat_stats = calc_stats(iats)
        else:
            iat_stats = {"total": 0, "mean": 0, "std": 0, "max": 0, "min": 0}
        features[f'{dir.capitalize()} IAT Total'] = iat_stats["total"]
        features[f' {dir.capitalize()} IAT Mean'] = iat_stats["mean"]
        features[f' {dir.capitalize()} IAT Std'] = iat_stats["std"]
        features[f' {dir.capitalize()} IAT Max'] = iat_stats["max"]
        features[f' {dir.capitalize()} IAT Min'] = iat_stats["min"]

        # 速率统计
        count = len(stats["packets"])
        features[f'{dir.capitalize()} Packets/s'] = count / (flow_duration / 1e6) if flow_duration > 0 else 0

    # === 全局统计 ===
    # 流级统计
    all_lengths = flow_stats["forward"]["lengths"] + flow_stats["backward"]["lengths"]
    all_times = sorted(flow_stats["forward"]["times"] + flow_stats["backward"]["times"])

    # 流量速率
    features['Flow Bytes/s'] = sum(all_lengths) / (flow_duration / 1e6) if flow_duration > 0 else 0
    features[' Flow Packets/s'] = len(packets) / (flow_duration / 1e6) if flow_duration > 0 else 0

    # 标志位统计
    flags_mapping = {
        'FIN': 0x01, 'SYN': 0x02, 'RST': 0x04,
        'PSH': 0x08, 'ACK': 0x10, 'URG': 0x20,
        'CWR': 0x80, 'ECE': 0x40
    }
    for name, mask in flags_mapping.items():
        features[f'{name} Flag Count'] = sum(1 for f in all_flags if f & mask)

    # 其他特征
    features[' Flow Duration'] = flow_duration
    features[' Total Fwd Packets'] = len(flow_stats["forward"]["packets"])
    features[' Total Backward Packets'] = len(flow_stats["backward"]["packets"])
    features['Total Length of Fwd Packets'] = sum(flow_stats["forward"]["lengths"])
    features[' Total Length of Bwd Packets'] = sum(flow_stats["backward"]["lengths"])
    features[' Down/Up Ratio'] = (len(flow_stats["backward"]["packets"]) /
                                  (len(flow_stats["forward"]["packets"]) or 1))
    features[' Packet Length Mean'] = np.mean(all_lengths) if all_lengths else 0
    features[' Packet Length Std'] = np.std(all_lengths, ddof=1) if all_lengths else 0
    features[' Packet Length Variance'] = np.var(all_lengths, ddof=1) if all_lengths else 0
    features[' Min Packet Length'] = min(all_lengths) if all_lengths else 0
    features[' Max Packet Length'] = max(all_lengths) if all_lengths else 0

    # === 特殊特征 ===
    # 目标端口（取第一个反向包的目标端口）
    if flow_stats["backward"]["packets"]:
        pkt = flow_stats["backward"]["packets"][0]
        if TCP in pkt:
            features[' Destination Port'] = pkt[TCP].dport
        elif UDP in pkt:
            features[' Destination Port'] = pkt[UDP].dport
    else:
        features[' Destination Port'] = 0

    # 移除不支持的特征
    valid_features = {k: v for k, v in features.items() if k not in UNSUPPORTED_FEATURES}

    # 处理可能的NaN
    for k, v in valid_features.items():
        if np.isnan(v):
            valid_features[k] = 0.0

    return valid_features

# # 示例使用
# data =Traffic.capture_pcap('WLAN',"async_capture.pcap",60,sign=1)
# i=0
# result = extract_features(data)
#
# print(result)