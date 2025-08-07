import atexit
from django.apps import AppConfig
from .models import NormalTrafficRecord

class TrafficMonitorConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'traffic_monitor'

    def ready(self):
        def clear_normal_traffic_on_exit():
            NormalTrafficRecord.objects.all().delete()
        atexit.register(clear_normal_traffic_on_exit)
