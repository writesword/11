import shutil
import json
import time
import uuid
import threading
import queue
from collections import defaultdict
from scapy.all import AsyncSniffer, wrpcap, get_working_ifaces
import logging
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import joblib
import numpy as np
import pandas as pd
import socket
from datetime import datetime, timedelta
import atexit
from Dataprocessing import Predict
from scapy.all import rdpcap
import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'djangoProject.settings')
django.setup()
from NIDS.models import AbnormalTrafficRecord, NormalTrafficRecord
from django.db import transaction
import psutil  # 导入 psutil 库

logging.basicConfig(
    filename='D:\\Bysj\\djangoProject\\pacp\\w_log\\flow_monitor.log',
    level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RealTimeFlowMonitor:
    def __init__(self, model_path, label_encoder_path, scaler_path, feature_columns_path, interface,
                 batch_file_dir, batch_file_name, input_folder, outfile_folder,
                 inactive_timeout=300, max_groups=1000, monitor_ports=None):
        try:
            self.model = joblib.load(model_path)
            self.label_encoder = joblib.load(label_encoder_path)
            self.scaler = joblib.load(scaler_path)
            self.feature_columns = joblib.load(feature_columns_path)
            logging.info("模型组件加载成功")
        except Exception as e:
            logging.error(f"模型加载失败: {str(e)}")
            raise

        self.group_buffers = defaultdict(list)
        self.group_timestamps = {}
        self.lock = threading.Lock()
        self.file_lock = threading.Lock()
        self.cleanup_lock = threading.Lock()
        self.inactive_timeout = inactive_timeout
        self.max_groups = max_groups
        self.interface = interface
        self.monitor_ports = monitor_ports if monitor_ports else []

        self.batch_file_dir = os.path.abspath(batch_file_dir)
        self.batch_file_name = batch_file_name
        self.input_folder = os.path.abspath(input_folder)
        self.outfile_folder = os.path.abspath(outfile_folder)
        self.warning_folder = r"D:\Bysj\djangoProject\pacp\warning"

        os.makedirs(input_folder, exist_ok=True)
        os.makedirs(outfile_folder, exist_ok=True)
        os.makedirs(self.warning_folder, exist_ok=True)

        self._stopping = False
        self.packet_queue = queue.Queue()
        self.processing_files = set()

        if self.monitor_ports:
            port_filter = " or ".join([f"port {port}" for port in self.monitor_ports])
            filter_rule = f"ip and ({port_filter})"
        else:
            filter_rule = "ip"

        self.sniffer = AsyncSniffer(
            filter=filter_rule,
            prn=self._packet_handler,
            store=False,
            iface=self.interface
        )

        self.executor = ThreadPoolExecutor(max_workers=4)
        atexit.register(self._cleanup_on_exit)

        self.buffer_counts_history = []
        self.last_buffer_count_time = time.time()

        self.local_ip = self.get_ip_address()
        print(self.local_ip)

    def _generate_temp_filename(self, group_key):
        src_ip, dst_ip, proto, dst_port = group_key
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d%H%M%S%f")
        rand_str = uuid.uuid4().hex[:6]
        return f"{src_ip}-{dst_ip}-{dst_port}-{proto}_{timestamp}_{rand_str}_{abs(hash(group_key))}.pcap"

    def _get_group_key(self, pkt):
        if 'IP' in pkt:
            src = pkt['IP'].src
            dst = pkt['IP'].dst
            proto = pkt['IP'].proto
            if 'TCP' in pkt:
                return (src, dst, proto, pkt['TCP'].dport)
            elif 'UDP' in pkt:
                return (src, dst, proto,  pkt['UDP'].dport)
            elif 'ICMP' in pkt:
                # 对于 ICMP 协议，由于没有端口信息，可使用 0 作为端口
                return (src, dst, proto,0)
        return None

    def _packet_handler(self, pkt):
        if 'IP' in pkt and pkt['IP'].src == self.local_ip:
            return  # 忽略本机发出的数据包
        self.packet_queue.put(pkt)
        current_time = time.time()
        if current_time - self.last_buffer_count_time >= 60:
            self.buffer_counts_history.append(len(self.group_buffers))
            self.last_buffer_count_time = current_time

    def _process_packets(self):
        while True:
            pkt = self.packet_queue.get()
            group_key = self._get_group_key(pkt)
            if not group_key:
                continue
            with self.lock:
                if len(self.group_buffers) >= self.max_groups:
                    oldest = min(self.group_timestamps, key=self.group_timestamps.get)
                    self._trigger_processing(oldest)
                self.group_buffers[group_key].append(pkt)
                self.group_timestamps[group_key] = time.time()

    def _check_inactive_groups(self):
        while not self._stopping:
            time.sleep(10)
            now = time.time()
            with self.lock:
                timeout_groups = [
                    k for k, t in self.group_timestamps.items()
                    if (now - t) > self.inactive_timeout
                ]
                for group_key in timeout_groups:
                    packets = self.group_buffers[group_key]
                    if len(packets) < 10:
                        logging.debug(f"分组 {group_key} 包数少于 10 个，已丢弃")
                        del self.group_buffers[group_key]
                        del self.group_timestamps[group_key]
                        continue
                    if not self._stopping:
                        self._trigger_processing(group_key)

    def _trigger_processing(self, group_key):
        if group_key not in self.group_buffers:
            return
        packets = self.group_buffers.pop(group_key)
        del self.group_timestamps[group_key]
        self.executor.submit(self._process_group, group_key, packets)

    def get_attack_weight(self, attack_type):
        weights = {
            'BENIGN': 0,
            'Bot': 2,
            'DDoS': 4,
            'DoS': 3,
            'FTP-Patator': 2,
            'Heartbleed': 5,
            'Infiltration': 4,
            'PortScan': 3,
            'SSH-Patator': 2,
            'Web Attack': 3
        }
        return weights.get(attack_type, 0)

    def get_history_weight(self, src_ip):
        one_day_ago = datetime.now() - timedelta(days=1)
        attack_count = AbnormalTrafficRecord.objects.filter(src_ip=src_ip, timestamp__gte=one_day_ago).count()

        return attack_count

    def get_anomaly_weight(self, probability):
        return 1 if probability > 0.95 else 0

    def _process_group(self, group_key, packets):
        input_path = None
        outfile_path = None
        try:
            temp_filename = self._generate_temp_filename(group_key)
            input_path = os.path.join(self.input_folder, temp_filename)
            with self.file_lock:
                wrpcap(input_path, packets)
            temp_filename2 = temp_filename.replace(".pcap", ".pcap_Flow.csv")
            outfile_path = os.path.join(self.outfile_folder, temp_filename2)

            self.processing_files.add(input_path)
            self.processing_files.add(outfile_path)

            if self._execute_batch_processing(input_path, self.outfile_folder):
                with self.file_lock:
                    predictions, probabilities = Predict.predict_with_model(
                        outfile_path,
                        self.model,
                        self.label_encoder,
                        self.scaler,
                        self.feature_columns
                    )

                src_ip, dst_ip, proto, dst_port = group_key

                # 过滤非BENIGN的预测结果，并找到概率最高的异常
                non_benign_indices = [i for i, pred in enumerate(predictions) if pred != "BENIGN"]
                if non_benign_indices:
                    # 获取所有非BENIGN的预测和概率
                    abnormal_predictions = [predictions[i] for i in non_benign_indices]
                    abnormal_probs = [probabilities[i] for i in non_benign_indices]
                    # 找到概率最高的异常
                    max_prob_index = np.argmax(abnormal_probs)
                    worst_attack_type = abnormal_predictions[max_prob_index]
                    worst_probability = abnormal_probs[max_prob_index]

                    logging.warning(f"🚨 恶意流量告警 {group_key} - {worst_attack_type} (概率: {worst_probability:.2f})")
                    warning_pcap_path = os.path.join(self.warning_folder, os.path.basename(input_path))
                    shutil.copy2(input_path, warning_pcap_path)

                    # 计算风险分数（使用最高概率的攻击类型）
                    attack_weight = self.get_attack_weight(worst_attack_type)
                    history_weight = self.get_history_weight(src_ip)
                    anomaly_weight = self.get_anomaly_weight(worst_probability)
                    risk_score = attack_weight + history_weight + anomaly_weight
                    risk_level = 'high' if risk_score >= 5 else 'medium' if risk_score >= 3 else 'low'

                    # 记录异常流量（仅保留最高风险的一条记录）
                    AbnormalTrafficRecord.objects.create(
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        proto=proto,
                        src_port=0,
                        dst_port=dst_port,
                        result=worst_attack_type,
                        risk_score=risk_score,
                        risk_level=risk_level,
                        prediction_probability=worst_probability,
                        temp_filename=temp_filename
                    )
                else:
                    # 所有预测均为BENIGN，记录正常流量
                    logging.info(f"正常流量 {group_key}")
                    with transaction.atomic():
                        NormalTrafficRecord.objects.create(
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            proto=proto,
                            src_port=0,
                            dst_port=dst_port,
                            result=predictions[0],  # 任意取一个BENIGN结果即可
                            temp_filename=temp_filename
                        )
                        # 清理旧的正常记录
                        if NormalTrafficRecord.objects.count() > 100:
                            oldest_normal = NormalTrafficRecord.objects.order_by('timestamp').first()
                            oldest_normal.delete()
        except Exception as e:
            logging.error(f"处理分组 {group_key} 失败: {str(e)}", exc_info=True)
        finally:
            if input_path in self.processing_files:
                self.processing_files.remove(input_path)
            if outfile_path in self.processing_files:
                self.processing_files.remove(outfile_path)
            self._check_and_cleanup_temp_folders()

    def _execute_batch_processing(self, input_pcap, outfile_folder):
        try:
            cmd = [
                os.path.join(self.batch_file_dir, self.batch_file_name),
                input_pcap,
                outfile_folder
            ]
            with self.file_lock:
                result = subprocess.run(
                    cmd,
                    cwd=self.batch_file_dir,
                    capture_output=True,
                    text=True,
                    check=True
                )
            input_name = os.path.basename(input_pcap)
            outfile_path = os.path.join(outfile_folder, input_name.replace(".pcap", ".pcap_Flow.csv"))
            logging.debug(f"批处理输出: {result.stdout[:200]}")
            return os.path.exists(outfile_path)
        except subprocess.CalledProcessError as e:
            logging.error(f"批处理失败: {e.stderr[:500]}")
            return False
        except Exception as e:
            logging.error(f"批处理异常: {str(e)}")
            return False

    def _cleanup_files(self, paths):
        for path in paths:
            if not path or not os.path.exists(path):
                continue
            try:
                os.remove(path)
                logging.debug(f"清理临时文件: {path}")
            except Exception as e:
                logging.error(f"文件清理失败 {path}: {str(e)}")

    def _cleanup_on_exit(self):
        logging.info("系统退出，跳过临时文件清理，依赖 _check_and_cleanup_temp_folders")
        pass

    def _get_folder_size(self, folder):
        total_size = 0
        for root, dirs, files in os.walk(folder):
            for file in files:
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)
        return total_size

    def _check_and_cleanup_temp_folders(self):
        with self.cleanup_lock:
            for folder in [self.input_folder, self.outfile_folder, self.warning_folder]:
                folder_size = self._get_folder_size(folder)
                if folder_size > 200 * 1024 * 1024:  # 200MB
                    files = []
                    for root, dirs, files_in_dir in os.walk(folder):
                        for file in files_in_dir:
                            file_path = os.path.join(root, file)
                            if file_path not in self.processing_files:
                                files.append((file_path, os.path.getmtime(file_path), os.path.getsize(file_path)))
                    files.sort(key=lambda x: x[1])  # 按修改时间排序
                    space_to_free = 100 * 1024 * 1024  # 释放 100MB
                    freed_space = 0
                    for file_path, _, file_size in files:
                        if freed_space >= space_to_free:
                            break
                        try:
                            os.remove(file_path)
                            freed_space += file_size
                            logging.debug(f"清理临时文件以释放空间: {file_path}")
                        except Exception as e:
                            logging.error(f"清理文件失败 {file_path}: {str(e)}")

    def start(self):
        processor = threading.Thread(
            target=self._process_packets,
            name="PacketProcessor",
            daemon=True
        )
        processor.start()
        checker = threading.Thread(
            target=self._check_inactive_groups,
            name="TimeoutChecker",
            daemon=True
        )
        checker.start()
        self.sniffer.start()
        logging.info(f"监控系统已启动于接口 {self.interface}")

    def stop(self):
        self._stopping = True
        self.sniffer.stop()
        self.executor.shutdown(wait=False)
        logging.info("监控系统已停止")

    @staticmethod
    def get_available_interfaces():
        return [iface.name for iface in get_working_ifaces()]

    def get_current_group_count(self):
        return len(self.group_buffers)

    def get_buffer_counts(self):
        return self.buffer_counts_history

    def get_ip_address(self):
        """
        根据网络接口名称获取对应的 IP 地址
        """
        try:
            net_if_addrs = psutil.net_if_addrs()
            if self.interface in net_if_addrs:
                for addr in net_if_addrs[self.interface]:
                    if addr.family == socket.AF_INET:
                        return addr.address
                        logging.info(f"本机IP 地址: {str(addr.address)}")
            return None
        except Exception as e:
            logging.error(f"获取 IP 地址失败: {str(e)}")
            return None

    def process_pcap_file(self, pcap_file_path):
        """处理PCAP文件并进行预测"""
        try:
            local_ip = self.get_ip_address()
            packets = rdpcap(pcap_file_path)
            group_buffers = defaultdict(list)

            for pkt in packets:
                if 'IP' in pkt and pkt['IP'].src == local_ip:
                    continue
                group_key = self._get_group_key(pkt)
                if group_key:
                    group_buffers[group_key].append(pkt)

            results = []
            for group_key, group_packets in group_buffers.items():
                if len(group_packets) < 10:
                    logging.debug(f"分组 {group_key} 包数少于 10 个，已丢弃")
                    continue

                temp_filename = self._generate_temp_filename(group_key)
                input_path = os.path.join(self.input_folder, temp_filename)

                with self.file_lock:
                    wrpcap(input_path, group_packets)

                if self._execute_batch_processing(input_path, self.outfile_folder):
                    temp_filename2 = temp_filename.replace(".pcap", ".pcap_Flow.csv")
                    outfile_path = os.path.join(self.outfile_folder, temp_filename2)

                    predictions, probabilities = Predict.predict_with_model(
                        outfile_path,
                        self.model,
                        self.label_encoder,
                        self.scaler,
                        self.feature_columns
                    )

                    src_ip, dst_ip, proto, dst_port = group_key

                    non_benign_indices = [i for i, pred in enumerate(predictions) if pred != "BENIGN"]
                    if non_benign_indices:
                        abnormal_predictions = [predictions[i] for i in non_benign_indices]
                        abnormal_probs = [probabilities[i] for i in non_benign_indices]
                        max_prob_index = np.argmax(abnormal_probs)
                        worst_attack_type = abnormal_predictions[max_prob_index]
                        worst_probability = abnormal_probs[max_prob_index]

                        logging.warning(
                            f"恶意流量告警 {group_key} - {worst_attack_type} (概率: {worst_probability:.2f})")
                        warning_pcap_path = os.path.join(self.warning_folder, os.path.basename(input_path))
                        shutil.move(input_path, warning_pcap_path)

                        attack_weight = self.get_attack_weight(worst_attack_type)
                        history_weight = self.get_history_weight(src_ip)
                        anomaly_weight = self.get_anomaly_weight(worst_probability)
                        risk_score = attack_weight + history_weight + anomaly_weight
                        risk_level = 'high' if risk_score >= 7 else 'medium' if risk_score >= 5 else 'low'

                        AbnormalTrafficRecord.objects.create(
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            proto=proto,
                            src_port=0,
                            dst_port=dst_port,
                            result=worst_attack_type,
                            risk_score=risk_score,
                            risk_level=risk_level,
                            prediction_probability=worst_probability,
                            temp_filename=temp_filename,
                            timestamp=datetime.now()
                        )

                        results.append({
                            'group_key': group_key,
                            'is_abnormal': True,
                            'attack_type': worst_attack_type,
                            'probability': worst_probability,
                            'risk_level': risk_level
                        })
                    else:
                        logging.info(f"正常流量 {group_key}")
                        with transaction.atomic():
                            NormalTrafficRecord.objects.create(
                                src_ip=src_ip,
                                dst_ip=dst_ip,
                                proto=proto,
                                src_port=0,
                                dst_port=dst_port,
                                result=predictions[0],
                                temp_filename=temp_filename,
                                timestamp=datetime.now()
                            )
                            if NormalTrafficRecord.objects.count() > 100:
                                oldest_normal = NormalTrafficRecord.objects.order_by('timestamp').first()
                                oldest_normal.delete()

                        input_pcap_path = os.path.join(self.input_folder, os.path.basename(input_path))
                        shutil.move(input_path, input_pcap_path)

                        results.append({
                            'group_key': group_key,
                            'is_abnormal': False,
                            'result': predictions[0]
                        })

                    if os.path.exists(outfile_path):
                        os.remove(outfile_path)
                        logging.info(f"删除 CSV 文件: {outfile_path}")
                else:
                    logging.error(f"批处理失败，无法处理分组 {group_key} 的文件: {input_path}")

            if os.path.exists(pcap_file_path):
                os.remove(pcap_file_path)
                logging.info(f"删除 PCAP 文件: {pcap_file_path}")

            return results

        except Exception as e:
            logging.error(f"处理PCAP文件时发生错误: {str(e)}")
            return False, f"处理文件时发生错误: {str(e)}"

if __name__ == "__main__":
    config_path = "../config.json"
    with open(config_path, 'r') as f:
        config = json.load(f)
    inactive_timeout = int(input("请输入非活动超时时间（秒），默认 300: ") or 300)
    max_groups = int(input("请输入最大组数量，默认 1000: ") or 1000)
    monitor_ports_input = input("请输入监控的端口，多个端口用逗号分隔，默认全部监控: ")
    monitor_ports = [int(port) for port in monitor_ports_input.split(',') if port]
    monitor = RealTimeFlowMonitor(
        model_path=config['model_path'],
        label_encoder_path=config['label_encoder_path'],
        scaler_path=config['scaler_path'],
        feature_columns_path=config['feature_columns_path'],
        interface=config['interface'],
        batch_file_dir=config['batch_file_dir'],
        batch_file_name=config['batch_file_name'],
        input_folder=config['input_folder'],
        outfile_folder=config['outfile_folder'],
        inactive_timeout=inactive_timeout,
        max_groups=max_groups,
        monitor_ports=monitor_ports
    )
    try:
        print("可用网络接口:", RealTimeFlowMonitor.get_available_interfaces())
        monitor.start()
        ip = monitor.get_ip_address()
        if ip:
            print(f"接口 {monitor.interface} 的 IP 地址是: {ip}")
        else:
            print(f"未找到接口 {monitor.interface} 的 IP 地址")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        monitor.stop()