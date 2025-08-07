from django.contrib.auth.models import User
from django.db import models
from django.utils import timezone
from django.utils.translation import gettext_lazy as _

class AbnormalTrafficRecord(models.Model):
    src_ip = models.GenericIPAddressField()
    dst_ip = models.GenericIPAddressField()
    proto = models.IntegerField()
    src_port = models.IntegerField()
    dst_port = models.IntegerField()
    result = models.CharField(max_length=100)
    timestamp = models.DateTimeField(auto_now_add=True)
    risk_score = models.IntegerField(default=0)
    risk_level = models.CharField(
        max_length=10,
        choices=[('low', 'Low'), ('medium', 'Medium'), ('high', 'High')],
        default='low'
    )
    prediction_probability = models.FloatField(default=0.0)
    temp_filename = models.CharField(max_length=255, blank=True, null=True)
    def __str__(self):
        return f"{self.src_ip} -> {self.dst_ip} ({self.proto}): {self.result}"

class NormalTrafficRecord(models.Model):
    src_ip = models.GenericIPAddressField()
    dst_ip = models.GenericIPAddressField()
    proto = models.IntegerField()
    src_port = models.IntegerField()
    dst_port = models.IntegerField()
    result = models.CharField(max_length=100, default="BENIGN")
    timestamp = models.DateTimeField(auto_now_add=True)
    temp_filename = models.CharField(max_length=255, blank=True, null=True)  # 新增字段

    def __str__(self):
        return f"{self.src_ip} -> {self.dst_ip} ({self.proto}): {self.result}"

class BlockedIP(models.Model):
    ip_address = models.GenericIPAddressField(
        _('阻止的IP地址'),
        unique=True,
        help_text='需要阻止访问的IP地址'
    )
    created_at = models.DateTimeField(
        _('创建时间'),
        auto_now_add=True,
        help_text='自动记录阻止时间'
    )
    reason = models.CharField(
        _('阻止原因'),
        max_length=200,
        blank=True,
        help_text='可选：阻止该IP的具体原因'
    )

    class Meta:
        verbose_name = _('阻止IP')
        verbose_name_plural = _('阻止IP列表')
        ordering = ['-created_at']

    def __str__(self):
        return self.ip_address
class NotificationLog(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    ip_address = models.GenericIPAddressField()
    notified_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'ip_address')  # Ensure no duplicate notifications per user/IP
        verbose_name = '通知记录'
        verbose_name_plural = '通知记录'

    def __str__(self):
        return f"{self.user.username} - {self.ip_address}"