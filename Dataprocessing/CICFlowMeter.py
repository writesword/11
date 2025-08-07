import subprocess
import os

# 定义批处理文件所在的目录
batch_file_dir = r"D:\Bysj\djangoProject\cicflow\bin"
# 定义批处理文件的完整路径
batch_file_path = os.path.join(batch_file_dir, "cfm.bat")

# 定义输入的 pcap 文件路径和输出文件夹路径
input_pcap_file = "D:\Bysj\djangoProject\Dataprocessing/capture.pcap"
output_folder = "D:\Bysj\djangoProject\pacp\outfile"

try:
    # 构建要运行的命令
    command = [batch_file_path, input_pcap_file, output_folder]
    # 运行命令
    result = subprocess.run(command, cwd=batch_file_dir, capture_output=True, text=True, check=True)
    # 打印命令的标准输出
    print("命令执行成功，标准输出如下：")
    print(result.stdout)
except subprocess.CalledProcessError as e:
    # 打印命令执行失败的错误信息
    print(f"命令执行失败，错误信息如下：")
    print(e.stderr)
except FileNotFoundError:
    # 打印批处理文件未找到的错误信息
    print(f"错误：未找到批处理文件 {batch_file_path}。")