from django.contrib import admin
# admin.py
from django.contrib import admin
from .models import BlockedIP

@admin.register(BlockedIP)
class BlockedIPAdmin(admin.ModelAdmin):
    list_display = ('ip_address', 'created_at', 'reason')
    search_fields = ('ip_address', 'reason')
    list_filter = ('created_at',)
# Register your models here.
