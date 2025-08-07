from scapy.all import sniff, get_working_ifaces,wrpcap
from threading import Thread
import time
# 打印所有可用的网络适配器
# 流量捕获模块
def capture_pcap(interface,output_file="capture.pcap", duration=60, sign="time"):
    available_ifaces = get_working_ifaces()

    print("Available interfaces:")
    for iface in available_ifaces:
        print(iface.name)
    selected_iface = None
    for iface in available_ifaces:
        if iface.name.lower() == interface.lower():
            selected_iface = iface
            break

    if not selected_iface:
        print(f"未找到网络接口: {interface}")
        return []

    print(f"开始在 {interface} 捕获流量...")
    try:
        if sign == "time":
            packets = sniff(iface=selected_iface, timeout=duration, store=True)
        else:
            packets = sniff(iface=selected_iface, count=duration, store=True)
        wrpcap(output_file, packets)
        print(f"已保存 {len(packets)} 个数据包到 {output_file}")
        return packets
    except Exception as e:
        print(f"捕获失败: {e}")
        return []
def continuous_capture(interface, output_prefix="capture_", interval=60):
    """
    按时间间隔循环捕获数据包
    :param interval: 每次捕获的时间间隔（秒）
    """
    while True:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_file = f"{output_prefix}{timestamp}.pcap"
        capture_pcap(interface, output_file, duration=interval)
def async_capture(interface, output_file="async_capture.pcap"):
    """
    使用线程异步捕获数据包
    """
    thread = Thread(target=capture_pcap, args=(interface, output_file))
    thread.start()
    return thread

