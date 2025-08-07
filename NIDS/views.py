import logging
import json
import shutil
import threading
import os
import logging
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.core.mail import send_mail
from django.conf import settings
from .models import NormalTrafficRecord, AbnormalTrafficRecord, BlockedIP, NotificationLog
from Monitor.RealTimeFlowMonitor import RealTimeFlowMonitor
from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404
from django.http import HttpResponseRedirect
from .forms import IPBlockForm, CustomUserCreationForm
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.contrib import messages
from django.contrib.auth import login as auth_login
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

monitor = None
auto_block_enabled = True

def user_login(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('index')
        else:
            messages.error(request, '用户名或密码错误，请重试。')
    return render(request, 'login.html')

config_path = './config.json'
with open(config_path, 'r') as f:
    config = json.load(f)

def is_admin(user):
    return user.is_authenticated and user.is_superuser

@login_required(login_url='login')
@user_passes_test(is_admin, login_url='login')
def delete_user(request, user_id):
    user = get_object_or_404(User, id=user_id)
    if request.method == 'POST':
        user.delete()
        messages.success(request, f'用户 {user.username} 删除成功！')
        return redirect('user_list')
    return redirect('user_list')

@login_required(login_url='login')
@user_passes_test(is_admin, login_url='login')
def user_list(request):
    if request.method == 'POST':
        form = CustomUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            messages.success(request, f'用户 {user.username} 创建成功！')
            return redirect('user_list')
        else:
            messages.error(request, '请修正以下错误：')
    else:
        form = CustomUserCreationForm()
    users = User.objects.all()
    return render(request, 'user_list.html', {'form': form, 'users': users})

@login_required(login_url='login')
@user_passes_test(is_admin, login_url='login')
def add_user(request):
    if request.method == 'POST':
        form = CustomUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            messages.success(request, f'用户 {user.username} 创建成功！')
            return redirect('user_list')
        else:
            messages.error(request, '请修正以下错误：')
            users = User.objects.all()
            return render(request, 'user_list.html', {'form': form, 'users': users})
    else:
        form = CustomUserCreationForm()
    users = User.objects.all()
    return render(request, 'user_list.html', {'form': form, 'users': users})

@login_required(login_url='login')
def index(request):
    global monitor
    monitoring_enabled = monitor is not None and monitor.sniffer.running
    interfaces = RealTimeFlowMonitor.get_available_interfaces()
    context = {
        'monitoring_enabled': monitoring_enabled,
        'interfaces': interfaces
    }
    return render(request, 'index.html', context)

@login_required(login_url='login')
def toggle_monitoring(request):
    global monitor
    if request.method == 'POST':
        inactive_timeout_input = request.POST.get('inactive_timeout')
        max_groups_input = request.POST.get('max_groups')
        interface = request.POST.get('interface')
        inactive_timeout = int(inactive_timeout_input) if inactive_timeout_input else config['inactive_timeout']
        max_groups = int(max_groups_input) if max_groups_input else config['max_groups']
        interface = interface if interface else config['interface']
        if monitor is None or not monitor.sniffer.running:
            monitor = RealTimeFlowMonitor(
                model_path=config['model_path'],
                label_encoder_path=config['label_encoder_path'],
                scaler_path=config['scaler_path'],
                feature_columns_path=config['feature_columns_path'],
                interface=interface,
                batch_file_dir=config['batch_file_dir'],
                batch_file_name=config['batch_file_name'],
                input_folder=config['input_folder'],
                outfile_folder=config['outfile_folder'],
                inactive_timeout=inactive_timeout,
                max_groups=max_groups
            )
            monitor.start()
        else:
            monitor.stop()
            monitor = None
    return redirect('index')

@login_required(login_url='login')
def traffic_analysis(request):
    global monitor
    search_query = request.GET.get('search', '')
    normal_traffic = NormalTrafficRecord.objects.all().order_by('-timestamp')
    if search_query:
        normal_traffic = normal_traffic.filter(
            src_ip__icontains=search_query) | normal_traffic.filter(
            dst_ip__icontains=search_query) | normal_traffic.filter(
            proto__icontains=search_query) | normal_traffic.filter(
            result__icontains=search_query)
    traffic_data = []
    for traffic in normal_traffic:
        traffic_data.append({
            'src_ip': traffic.src_ip,
            'dst_ip': traffic.dst_ip,
            'proto': traffic.proto,
            'src_port': traffic.src_port,
            'dst_port': traffic.dst_port,
            'result': traffic.result,
            'timestamp': traffic.timestamp,
            'is_abnormal': False,
            'temp_filename': traffic.temp_filename,
            'id': traffic.id
        })
    abnormal_traffic = AbnormalTrafficRecord.objects.all().order_by('-timestamp')
    if search_query:
        abnormal_traffic = abnormal_traffic.filter(
            src_ip__icontains=search_query) | abnormal_traffic.filter(
            dst_ip__icontains=search_query) | abnormal_traffic.filter(
            proto__icontains=search_query) | abnormal_traffic.filter(
            result__icontains=search_query)
    for traffic in abnormal_traffic:
        traffic_data.append({
            'src_ip': traffic.src_ip,
            'dst_ip': traffic.dst_ip,
            'proto': traffic.proto,
            'src_port': traffic.src_port,
            'dst_port': traffic.dst_port,
            'result': traffic.result,
            'timestamp': traffic.timestamp,
            'is_abnormal': True,
            'temp_filename': traffic.temp_filename,
            'id': traffic.id
        })
    paginator = Paginator(traffic_data, 10)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    context = {
        'traffic_data': page_obj,
        'search_query': search_query,
        'input_folder': monitor.input_folder if monitor else config['input_folder']
    }
    return render(request, 'traffic_analysis.html', context)

@login_required(login_url='login')
def alerts(request):
    search_query = request.GET.get('search', '')
    alerts = AbnormalTrafficRecord.objects.all().order_by('-timestamp')
    if search_query:
        alerts = alerts.filter(
            src_ip__icontains=search_query) | alerts.filter(
            dst_ip__icontains=search_query) | alerts.filter(
            result__icontains=search_query)
    paginator = Paginator(alerts, 10)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    context = {
        'page_obj': page_obj,
        'search_query': search_query
    }
    return render(request, 'alerts.html', context)

@login_required(login_url='login')
def ip_block(request):
    search_query = request.GET.get('search', '')
    blocked_ips = BlockedIP.objects.all()
    if search_query:
        blocked_ips = blocked_ips.filter(ip_address__icontains=search_query)
    paginator = Paginator(blocked_ips, 10)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    if request.method == 'POST':
        form = IPBlockForm(request.POST)
        if form.is_valid():
            form.save()
            return HttpResponseRedirect(request.path)
    else:
        form = IPBlockForm()
    context = {
        'form': form,
        'page_obj': page_obj,
        'search_query': search_query
    }
    return render(request, 'ip_block.html', context)

@login_required(login_url='login')
def get_current_group_count(request):
    global monitor
    if monitor:
        count = monitor.get_current_group_count()
        return JsonResponse({'count': count})
    return JsonResponse({'count': 0})

@login_required(login_url='login')
def get_buffer_counts(request):
    global monitor
    if monitor:
        counts = monitor.get_buffer_counts()
        return JsonResponse({'counts': counts})
    return JsonResponse({'counts': []})

@login_required(login_url='login')
@login_required(login_url='login')
def get_traffic_ratio(request):
    normal_count = NormalTrafficRecord.objects.count()
    abnormal_traffic = AbnormalTrafficRecord.objects.all()
    anomaly_types = {}
    for record in abnormal_traffic:
        if record.result in anomaly_types:
            anomaly_types[record.result] += 1
        else:
            anomaly_types[record.result] = 1
    total = normal_count + sum(anomaly_types.values())
    traffic_ratios = {
        '正常流量': (normal_count / total) * 100 if total > 0 else 0
    }
    for anomaly_type, count in anomaly_types.items():
        traffic_ratios[anomaly_type] = (count / total) * 100 if total > 0 else 0

    return JsonResponse(traffic_ratios)

@login_required(login_url='login')
def dashboard(request):
    return render(request, 'dashboard.html')

@login_required(login_url='login')
def unblock_ip(request, ip_address):
    blocked_ip = get_object_or_404(BlockedIP, ip_address=ip_address)
    blocked_ip.delete()
    return HttpResponseRedirect('/ip_block/')

@login_required(login_url='login')
def block_ip(request, ip_address):
    if not BlockedIP.objects.filter(ip_address=ip_address).exists():
        BlockedIP.objects.create(
            ip_address=ip_address,
            reason="来自入侵警报手动阻止"
        )
    return redirect('alerts')

@login_required(login_url='login')
@csrf_exempt
def toggle_auto_block(request):
    global auto_block_enabled
    if request.method == 'POST':
        data = json.loads(request.body)
        auto_block_enabled = data.get('auto_block', False)
        if auto_block_enabled:
            logging.info('启动风险策略线程')
            threading.Thread(target=risk_policy_thread, daemon=True).start()
        return JsonResponse({'message': f'自动阻止功能已{"开启" if auto_block_enabled else "关闭"}'})
    return JsonResponse({'message': '无效请求方法'}, status=405)

def risk_policy_thread():
    global auto_block_enabled
    logging.info('风险策略线程开始运行')
    while auto_block_enabled:
        try:
            high_risk_ips = AbnormalTrafficRecord.objects.filter(risk_level='high').values('src_ip').distinct()
            for ip in high_risk_ips:
                ip_address = ip['src_ip']
                if not BlockedIP.objects.filter(ip_address=ip_address).exists():
                    BlockedIP.objects.create(
                        ip_address=ip_address,
                        reason="高风险自动阻止"
                    )
            time.sleep(60)
        except Exception as e:
            logging.error(f"风险策略执行错误: {e}")
    logging.info('风险策略线程停止运行')

@login_required(login_url='login')
def get_auto_block_status(request):
    global auto_block_enabled
    return JsonResponse({'auto_block_enabled': auto_block_enabled})

@login_required(login_url='login')
def user_logout(request):
    logout(request)
    return redirect('login')

@login_required(login_url='login')
@csrf_exempt
def send_manual_notification(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        ip_address = data.get('ip_address')
        if not ip_address:
            return JsonResponse({'message': '无效的IP地址'}, status=400)

        risk_record = AbnormalTrafficRecord.objects.filter(src_ip=ip_address).order_by('-timestamp').first()
        if not risk_record:
            return JsonResponse({'message': '未找到相关警报记录'}, status=404)

        if NotificationLog.objects.filter(user=request.user, ip_address=ip_address).exists():
            return JsonResponse({'message': '已为此IP发送过通知'}, status=400)

        if not request.user.email:
            return JsonResponse({'message': '用户没有邮箱地址'}, status=400)

        subject = "手动触发的高风险流量警报"
        message = (
            f"尊敬的 {request.user.username}，\n\n"
            f"您手动触发了对IP地址 {ip_address} 的高风险流量警报通知。\n"
            f"详情：\n"
            f"- 源IP: {risk_record.src_ip}\n"
            f"- 目标IP: {risk_record.dst_ip}\n"
            f"- 协议: {risk_record.proto}\n"
            f"- 风险等级: {risk_record.risk_level.capitalize()}\n"
            f"- 风险评分: {risk_record.risk_score}\n"
            f"- 时间戳: {risk_record.timestamp}\n\n"
            f"请在仪表板中查看警报以获取更多详情。\n"
        )
        from_email = settings.EMAIL_HOST_USER
        recipient_list = [request.user.email]

        try:
            send_mail(
                subject=subject,
                message=message,
                from_email=from_email,
                recipient_list=recipient_list,
                fail_silently=False,
            )
            NotificationLog.objects.create(user=request.user, ip_address=ip_address)
            logging.info(f"手动邮件通知已发送至 {request.user.email}，关于IP {ip_address}")
            return JsonResponse({'message': '邮件通知已发送'})
        except Exception as e:
            logging.error(f"发送手动邮件至 {request.user.email} 时出错: {e}")
            return JsonResponse({'message': '发送邮件失败，请稍后重试'}, status=500)

    return JsonResponse({'message': '无效请求方法'}, status=405)

@login_required(login_url='login')
@csrf_exempt
def delete_record(request, model, pk):

    if request.method == 'POST':
        try:
            if model == 'abnormal':
                record = get_object_or_404(AbnormalTrafficRecord, pk=pk)
                file_path = os.path.join(settings.WARNING_FOLDER, record.temp_filename) if record.temp_filename else None
            elif model == 'normal':
                record = get_object_or_404(NormalTrafficRecord, pk=pk)
                file_path = os.path.join(settings.TEMP_INPUT_FOLDER, record.temp_filename) if record.temp_filename else None
            else:
                return JsonResponse({'message': '无效的模型类型'}, status=400)

            # 删除关联的 .pcap 文件
            if file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    logging.info(f"删除文件: {file_path} 由用户 {request.user.username}")
                except Exception as e:
                    logging.error(f"删除文件失败 {file_path}: {str(e)}")

            # 删除数据库记录
            record.delete()
            logging.info(f"删除记录: {model} ID={pk} 由用户 {request.user.username}")
            return JsonResponse({'message': '记录删除成功'})
        except Exception as e:
            logging.error(f"删除记录失败 {model} ID={pk}: {str(e)}")
            return JsonResponse({'message': '删除记录失败，请稍后重试'}, status=500)

    return JsonResponse({'message': '无效请求方法'}, status=405)


@login_required(login_url='login')
def upload_pcap(request):
    global monitor, processing_step
    logging.info("开始处理 PCAP 文件上传请求")
    processing_step = "开始处理 PCAP 文件上传请求"

    if request.method == 'POST':
        logging.debug("收到 POST 请求，开始处理文件上传")
        processing_step = "收到 POST 请求，开始处理文件上传"
        pcap_file = request.FILES.get('pcap_file')

        if not pcap_file:
            logging.warning("用户未选择文件")
            processing_step = "用户未选择文件"
            messages.error(request, '未选择文件')
            return redirect('traffic_analysis')

        # 保存文件到 update 文件夹
        update_folder = r"D:\Bysj\djangoProject\pacp\update"
        logging.debug(f"确保文件夹存在: {update_folder}")
        processing_step = f"确保文件夹存在: {update_folder}"
        os.makedirs(update_folder, exist_ok=True)

        file_path = os.path.join(update_folder, pcap_file.name)
        logging.info(f"准备保存文件到: {file_path}")
        processing_step = f"准备保存文件到: {file_path}"

        try:
            with open(file_path, 'wb+') as destination:
                for chunk in pcap_file.chunks():
                    destination.write(chunk)
            logging.info(f"文件成功保存: {file_path}")
            processing_step = f"文件成功保存: {file_path}"
        except Exception as e:
            logging.error(f"文件保存失败: {str(e)}", exc_info=True)
            processing_step = f"文件保存失败: {str(e)}"
            messages.error(request, f'文件保存失败: {str(e)}')
            return redirect('traffic_analysis')

        # 调用 process_pcap_file 处理文件
        if monitor:
            monitor.stop()  # 暂停实时监测
            processing_step = "暂停实时监测"

        if monitor is None:
            logging.warning("monitor 对象未初始化，正在初始化...")
            processing_step = "monitor 对象未初始化，正在初始化..."
            config_path = './config.json'
            with open(config_path, 'r') as f:
                config = json.load(f)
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

        logging.info("开始处理 PCAP 文件...")
        processing_step = "开始处理 PCAP 文件..."
        try:
            results = monitor.process_pcap_file(file_path)
            logging.debug(f"PCAP 处理完成，结果: {results}")
            processing_step = f"PCAP 处理完成，结果: {results}"

            if not results:
                logging.error("处理结果为空")
                processing_step = "处理结果为空"
                raise Exception("处理结果为空")

            logging.info("PCAP 文件处理成功")
            processing_step = "PCAP 文件处理成功"
            messages.success(request, '文件上传并分析成功')
        except Exception as e:
            logging.error(f"文件处理失败: {str(e)}", exc_info=True)
            processing_step = f"文件处理失败: {str(e)}"
            messages.error(request, f'文件处理失败: {str(e)}')
        finally:
            if monitor:
                monitor.start()  # 恢复实时监测
                processing_step = "恢复实时监测"

    logging.info("PCAP 文件上传请求处理完成")
    processing_step = "PCAP 文件上传请求处理完成"
    return redirect('traffic_analysis')

@login_required(login_url='login')
def get_processing_step(request):
    global processing_step
    return JsonResponse({'step': processing_step})