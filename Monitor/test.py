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
from datetime import datetime
import atexit
from Dataprocessing import Predict

# 导入 Django 相关模块并初始化
import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'djangoProject.settings')
django.setup()
from NIDS.models import AbnormalTrafficRecord, NormalTrafficRecord
from django.db import transaction
# 配置日志记录
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RealTimeFlowMonitor:
    def __init__(self, model_path, label_encoder_path, scaler_path, feature_columns_path, interface,
                 batch_file_dir, batch_file_name, input_folder, outfile_folder,
                 inactive_timeout=300, max_groups=1000):
        """
        改进版实时流量监控系统

        参数：
        model_path: 模型路径
        label_encoder_path: 标签编码器路径
        scaler_path: 特征缩放器路径
        interface: 监听的网络接口
        batch_file_dir: 批处理脚本目录
        batch_file_name: 批处理文件名
        output_folder: 临时文件输出目录
        inactive_timeout: 分组超时时间（秒）
        max_groups: 最大跟踪分组数
        """
        # 加载模型组件
        try:
            self.model = joblib.load(model_path)
            self.label_encoder = joblib.load(label_encoder_path)
            self.scaler = joblib.load(scaler_path)
            self.feature_columns = joblib.load(feature_columns_path)
            logging.info("模型组件加载成功")
        except Exception as e:
            logging.error(f"模型加载失败: {str(e)}")
            raise

        # 分组管理
        self.group_buffers = defaultdict(list)
        self.group_timestamps = {}
        self.lock = threading.Lock()
        self.file_lock = threading.Lock()
        self.inactive_timeout = inactive_timeout
        self.max_groups = max_groups
        self.interface = interface

        # 批处理配置
        self.batch_file_dir = os.path.abspath(batch_file_dir)
        self.batch_file_name = batch_file_name
        self.input_folder = os.path.abspath(input_folder)
        self.outfile_folder = os.path.abspath(outfile_folder)
        self.warning_folder = r"D:\Bysj\djangoProject\pacp\warning"

        # 创建必要的文件夹
        os.makedirs(input_folder, exist_ok=True)
        os.makedirs(outfile_folder, exist_ok=True)
        os.makedirs(self.warning_folder, exist_ok=True)

        self._stopping = False
        self.packet_queue = queue.Queue()

        # 网络嗅探器
        self.sniffer = AsyncSniffer(
            filter="ip",
            prn=self._packet_handler,
            store=False,
            iface=self.interface
        )

        # 线程池
        self.executor = ThreadPoolExecutor(max_workers=4)

        # 注册系统退出时的清理函数
        atexit.register(self._cleanup_on_exit)

        # 用于存储每 60 秒的缓冲区计数历史
        self.buffer_counts_history = []
        self.last_buffer_count_time = time.time()

    def _generate_temp_filename(self, group_key):
        """生成唯一临时文件名"""
        src_ip, dst_ip, proto, src_port, dst_port = group_key
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d%H%M%S%f")
        rand_str = uuid.uuid4().hex[:6]
        return f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{proto}_{timestamp}_{rand_str}_{abs(hash(group_key))}.pcap"

    def _get_group_key(self, pkt):
        """生成五元组标识"""
        if 'IP' in pkt:
            src = pkt['IP'].src
            dst = pkt['IP'].dst
            proto = pkt['IP'].proto

            if 'TCP' in pkt:
                return (src, dst, proto, pkt['TCP'].sport, pkt['TCP'].dport)
            elif 'UDP' in pkt:
                return (src, dst, proto, pkt['UDP'].sport, pkt['UDP'].dport)
        return None

    def _packet_handler(self, pkt):
        """数据包捕获回调"""
        self.packet_queue.put(pkt)
        # 检查是否过了 60 秒
        current_time = time.time()
        if current_time - self.last_buffer_count_time >= 60:
            self.buffer_counts_history.append(len(self.group_buffers))
            self.last_buffer_count_time = current_time

    def _process_packets(self):
        """数据包处理主循环"""
        while True:
            pkt = self.packet_queue.get()
            group_key = self._get_group_key(pkt)

            if not group_key:
                continue

            with self.lock:
                # 容量管理
                if len(self.group_buffers) >= self.max_groups:
                    oldest = min(self.group_timestamps, key=self.group_timestamps.get)
                    self._trigger_processing(oldest)

                # 更新分组状态
                self.group_buffers[group_key].append(pkt)
                self.group_timestamps[group_key] = time.time()

    def _check_inactive_groups(self):
        """超时分组检查"""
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
        """触发分组处理"""
        if group_key not in self.group_buffers:
            return

        packets = self.group_buffers.pop(group_key)
        del self.group_timestamps[group_key]
        self.executor.submit(self._process_group, group_key, packets)

    def _process_group(self, group_key, packets):
        """分组处理（线程安全版）"""
        input_path = None
        outfile_path = None
        try:
            # 生成唯一文件名
            temp_filename = self._generate_temp_filename(group_key)
            input_path = os.path.join(self.input_folder, temp_filename)

            # 原子化写入操作
            with self.file_lock:
                wrpcap(input_path, packets)
            temp_filename2 = temp_filename.replace(".pcap", ".pcap_Flow.csv")
            outfile_path = os.path.join(self.outfile_folder, temp_filename2)

            # 执行批处理
            if self._execute_batch_processing(input_path, self.outfile_folder):
                # 执行预测
                with self.file_lock:
                    prediction = Predict.predict_with_model(
                        outfile_path,
                        self.model,
                        self.label_encoder,
                        self.scaler,
                        self.feature_columns
                    )

                # 处理结果
                if prediction[0] != "BENIGN":
                    logging.warning(f"🚨 恶意流量告警 {group_key} - {prediction[0]}")
                    # 保留异常流量的 pcap 文件
                    warning_pcap_path = os.path.join(self.warning_folder, os.path.basename(input_path))
                    shutil.copy2(input_path, warning_pcap_path)
                    # 保存异常流量记录到 AbnormalTrafficRecord 表
                    src_ip, dst_ip, proto, src_port, dst_port = group_key
                    AbnormalTrafficRecord.objects.create(
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        proto=proto,
                        src_port=src_port,
                        dst_port=dst_port,
                        result=prediction[0]
                    )
                else:
                    logging.info(f"正常流量 {group_key}")
                    # 保存正常流量记录到 NormalTrafficRecord 表
                    with transaction.atomic():
                        src_ip, dst_ip, proto, src_port, dst_port = group_key
                        NormalTrafficRecord.objects.create(
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            proto=proto,
                            src_port=src_port,
                            dst_port=dst_port,
                            result=prediction[0]
                        )
                        if NormalTrafficRecord.objects.count() > 100:
                            oldest_normal = NormalTrafficRecord.objects.order_by('timestamp').first()
                            oldest_normal.delete()
        except Exception as e:
            logging.error(f"处理分组 {group_key} 失败: {str(e)}", exc_info=True)

        finally:
            # 安全清理临时文件
            self._cleanup_files([input_path, outfile_path])

    def _execute_batch_processing(self, input_pcap, outfile_folder):
        """执行批处理脚本"""
        try:
            cmd = [
                os.path.join(self.batch_file_dir, self.batch_file_name),
                input_pcap,
                outfile_folder
            ]

            # 带锁执行（如果批处理不支持并发）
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
        """安全清理文件"""
        for path in paths:
            if not path:
                continue

            try:
                if os.path.exists(path):
                    os.remove(path)
                    logging.debug(f"清理临时文件: {path}")
            except Exception as e:
                logging.error(f"文件清理失败 {path}: {str(e)}")

    def _cleanup_on_exit(self):
        """系统退出时清理临时文件"""
        try:
            for root, dirs, files in os.walk(self.input_folder):
                for file in files:
                    file_path = os.path.join(root, file)
                    os.remove(file_path)
                    logging.debug(f"系统退出时清理临时文件: {file_path}")
            for root, dirs, files in os.walk(self.outfile_folder):
                for file in files:
                    file_path = os.path.join(root, file)
                    os.remove(file_path)
                    logging.debug(f"系统退出时清理临时文件: {file_path}")
        except Exception as e:
            logging.error(f"系统退出时文件清理失败: {str(e)}")

    def start(self):
        """启动监控系统"""
        # 数据包处理线程
        processor = threading.Thread(
            target=self._process_packets,
            name="PacketProcessor",
            daemon=True
        )
        processor.start()

        # 超时检查线程
        checker = threading.Thread(
            target=self._check_inactive_groups,
            name="TimeoutChecker",
            daemon=True
        )
        checker.start()

        # 启动嗅探器
        self.sniffer.start()
        logging.info(f"监控系统已启动于接口 {self.interface}")

    def stop(self):
        """停止监控系统"""
        self._stopping = True
        self.sniffer.stop()
        self.executor.shutdown(wait=False)
        logging.info("监控系统已停止")

    @staticmethod
    def get_available_interfaces():
        """获取可用网络接口"""
        return [iface.name for iface in get_working_ifaces()]

    def get_current_group_count(self):
        """获取当前数据流组数"""
        return len(self.group_buffers)

    def get_buffer_counts(self):
        """获取每 60 秒的缓冲区计数历史"""
        return self.buffer_counts_history

if __name__ == "__main__":
    config_path = "../config.json"
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 实例化 RealTimeFlowMonitor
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
        inactive_timeout=config['inactive_timeout'],
        max_groups=config['max_groups']
    )

    try:
        print("可用网络接口:", RealTimeFlowMonitor.get_available_interfaces())
        monitor.start()
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        monitor.stop()