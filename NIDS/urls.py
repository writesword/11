from django.urls import path
from django.contrib.auth.decorators import login_required
from django.views.static import serve
from .views import (
    index, toggle_monitoring, traffic_analysis, alerts, ip_block, unblock_ip, block_ip,
    get_current_group_count, get_buffer_counts, get_traffic_ratio, dashboard, toggle_auto_block,
    get_auto_block_status, add_user, user_login, user_logout, user_list, delete_user,
    send_manual_notification, delete_record,upload_pcap,get_processing_step
)
from django.conf import settings

urlpatterns = [
    path('', user_login, name='login'),
    path('index/', index, name='index'),
    path('login/', user_login, name='login'),
    path('add_user/', add_user, name='add_user'),
    path('toggle_monitoring/', toggle_monitoring, name='toggle_monitoring'),
    path('traffic_analysis/', traffic_analysis, name='traffic_analysis'),
    path('alerts/', alerts, name='alerts'),
    path('ip_block/', ip_block, name='ip_block'),
    path('unblock/<str:ip_address>/', unblock_ip, name='unblock_ip'),
    path('get_current_group_count/', get_current_group_count, name='get_current_group_count'),
    path('get_buffer_counts/', get_buffer_counts, name='get_buffer_counts'),
    path('get_traffic_ratio/', get_traffic_ratio, name='get_traffic_ratio'),
    path('dashboard/', dashboard, name='dashboard'),
    path('block_ip/<str:ip_address>/', block_ip, name='block_ip'),
    path('toggle_auto_block/', toggle_auto_block, name='toggle_auto_block'),
    path('get_auto_block_status/', get_auto_block_status, name='get_auto_block_status'),
    path('logout/', user_logout, name='logout'),
    path('user_list/', user_list, name='user_list'),
    path('delete_user/<int:user_id>/', delete_user, name='delete_user'),
    path('send_manual_notification/', send_manual_notification, name='send_manual_notification'),
    path('temp_files/<path:path>', login_required(serve), {
        'document_root': settings.TEMP_INPUT_FOLDER
    }, name='serve_temp_file'),
    path('warning_files/<path:path>', login_required(serve), {
        'document_root': settings.WARNING_FOLDER
    }, name='serve_warning_file'),
    path('delete_record/<str:model>/<int:pk>/', delete_record, name='delete_record'),
    path('upload_pcap/', upload_pcap, name='upload_pcap'),
    path('get_processing_step/', get_processing_step, name='get_processing_step'),
]