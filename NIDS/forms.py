from django import forms
from django.contrib.auth.password_validation import MinimumLengthValidator, CommonPasswordValidator
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from django.core.validators import RegexValidator, EmailValidator
from django.core.exceptions import ValidationError
from .models import BlockedIP

class IPBlockForm(forms.ModelForm):
    class Meta:
        model = BlockedIP
        fields = ['ip_address', 'reason']
        widgets = {
            'reason': forms.TextInput(attrs={'placeholder': '可选：阻止原因'}),
        }

class CustomUserCreationForm(UserCreationForm):
    username = forms.CharField(
        label="用户名",
        max_length=150,
        required=True,
        validators=[RegexValidator(regex=r'^[\w.@+-]+$', message="用户名只能包含字母、数字和 @/./+/-/_ 字符。")],
        help_text="必需。不超过150个字符。仅限字母、数字和@/./+/-/_。",
    )

    email = forms.EmailField(
        label="邮箱",
        required=True,
        validators=[EmailValidator(message="请输入有效的邮箱地址。")],
        help_text="必需。请输入有效的邮箱地址。",
    )

    password1 = forms.CharField(
        label="密码",
        widget=forms.PasswordInput,
        help_text="密码不能与您的其他个人信息太相似，必须至少包含8个字符，不能是常用密码，不能完全是数字。",
    )

    password2 = forms.CharField(
        label="确认密码",
        widget=forms.PasswordInput,
        help_text="输入与之前相同的密码以进行验证。",
    )

    class Meta:
        model = User
        fields = ("username", "email", "password1", "password2")

    def clean_password1(self):
        password1 = self.cleaned_data.get("password1")
        if password1:
            if len(password1) < 8:
                raise ValidationError("密码必须至少包含8个字符。", code="password_too_short")
            if password1.isdigit():
                raise ValidationError("您的密码不能完全是数字。", code="password_entirely_numeric")
            from django.contrib.auth.password_validation import validate_password
            try:
                validate_password(password1, self.instance)
            except ValidationError as e:
                raise ValidationError(e)
        return password1

    def clean_password2(self):
        password1 = self.cleaned_data.get("password1")
        password2 = self.cleaned_data.get("password2")
        if password1 and password2 and password1 != password2:
            raise ValidationError("两次输入的密码不匹配。", code="password_mismatch")
        return password2