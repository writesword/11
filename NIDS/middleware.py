from django.http import HttpResponse
from django.core.mail import send_mail
from django.conf import settings
from NIDS.models import AbnormalTrafficRecord, BlockedIP, NotificationLog
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RiskPolicyMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        client_ip = self.get_client_ip(request)

        # 检查IP是否被封锁
        if BlockedIP.objects.filter(ip_address=client_ip).exists():
            return HttpResponse("IP因高风险被封锁", status=403)

        # 检查风险等级
        risk_records = AbnormalTrafficRecord.objects.filter(src_ip=client_ip).order_by('-timestamp')
        if risk_records.exists():
            risk_level = risk_records.first().risk_level
            if risk_level == 'high':
                # 如果用户已登录且未发送过通知，则发送邮件
                if request.user.is_authenticated and not NotificationLog.objects.filter(
                    user=request.user, ip_address=client_ip
                ).exists():
                    try:
                        self.send_high_risk_notification(request.user, client_ip, risk_records.first())
                        NotificationLog.objects.create(user=request.user, ip_address=client_ip)
                    except Exception as e:
                        logging.error(f"无法为IP {client_ip} 发送邮件通知: {e}")
                return HttpResponse("IP因高风险被封锁", status=403)
            elif risk_level == 'medium':
                response = self.get_response(request)
                response['X-Rate-Limit'] = '50%'
                return response
        return self.get_response(request)

    def get_client_ip(self, request):
        x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
        return x_forwarded_for.split(',')[0].strip() if x_forwarded_for else request.META.get('REMOTE_ADDR')

    def send_high_risk_notification(self, user, ip_address, risk_record):
        """向用户发送关于高风险IP的邮件通知。"""
        if not user.email:
            logging.warning(f"用户 {user.username} 没有邮箱地址")
            return

        subject = "高风险流量警报"
        message = (
            f"尊敬的 {user.username}，\n\n"
            f"检测到来自IP地址 {ip_address} 的高风险流量事件。\n"
            f"详情：\n"
            f"- 源IP: {risk_record.src_ip}\n"
            f"- 目标IP: {risk_record.dst_ip}\n"
            f"- 协议: {risk_record.proto}\n"
            f"- 风险等级: {risk_record.risk_level.capitalize()}\n"
            f"- 风险评分: {risk_record.risk_score}\n"
            f"- 时间戳: {risk_record.timestamp}\n\n"
            f"该IP已被封锁。请在仪表板中查看警报以获取更多详情。\n"
        )
        from_email = settings.EMAIL_HOST_USER
        recipient_list = [user.email]

        try:
            send_mail(
                subject=subject,
                message=message,
                from_email=from_email,
                recipient_list=recipient_list,
                fail_silently=False,
            )
            logging.info(f"邮件通知已发送至 {user.email}，关于高风险IP {ip_address}")
        except Exception as e:
            logging.error(f"发送邮件至 {user.email} 时出错: {e}")
            raise