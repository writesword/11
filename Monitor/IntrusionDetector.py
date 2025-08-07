import argparse
import signal
import sys
from scapy.all import *
from scapy.layers.http import HTTPRequest
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import Ether, ARP

class IntrusionDetector:
    def __init__(self):
        self.syn_count = 0
        self.arp_count = 0
        self.violations = 0
        self.unique_ips = set()
        self.syn_lock = Lock()
        self.arp_lock = Lock()
        self.vio_lock = Lock()
        self.blacklist = {"www.google.co.uk", "www.bbc.com"}
        self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() + 1)

    def _handle_syn(self, pkt):
        with self.syn_lock:
            self.syn_count += 1
            self.unique_ips.add(pkt[IP].src)

    def _handle_arp(self, pkt):
        with self.arp_lock:
            self.arp_count += 1
            print(f"[ARP Response] Sender MAC: {pkt[ARP].hwsrc} -> Target IP: {pkt[ARP].pdst}")

    def _handle_http(self, pkt):
        host = pkt[HTTPRequest].Host.decode()
        if host in self.blacklist:
            with self.vio_lock:
                self.violations += 1
                print(f"[Violation] Blacklisted URL accessed: {host}")
                print(f"Source: {pkt[IP].src} -> Destination: {pkt[IP].dst}")

    def packet_handler(self, pkt):
        if ARP in pkt and pkt[ARP].op == 2:  # ARP响应
            self.executor.submit(self._handle_arp, pkt)

        if IP in pkt and TCP in pkt:
            if pkt[TCP].flags & 0x02:  # SYN标志
                self.executor.submit(self._handle_syn, pkt)

            if pkt[TCP].dport == 80 and HTTPRequest in pkt:
                self.executor.submit(self._handle_http, pkt)

    def show_report(self, signum, frame):
        print("\n\n=== Intrusion Detection Report ===")
        print(f"SYN packets (potential flood): {self.syn_count}")
        print(f"Unique source IPs: {len(self.unique_ips)}")
        print(f"ARP responses (potential poisoning): {self.arp_count}")
        print(f"Blacklist violations: {self.violations}")
        self.executor.shutdown()
        sys.exit(0)


def run_ids(interface="eth0", verbose=False):
    detector = IntrusionDetector()
    signal.signal(signal.SIGINT, detector.show_report)

    print(f"Starting IDS on interface {interface}")
    print(f"Verbose mode: {'ON' if verbose else 'OFF'}")

    sniff(iface=interface, prn=detector.packet_handler, store=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Python Intrusion Detection System")
    parser.add_argument("-i", "--interface", default="WLAN", help="Network interface")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose mode")
    args = parser.parse_args()

    run_ids(interface=args.interface, verbose=args.verbose)