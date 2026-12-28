import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, EmailStr, Field, field_validator

PublicRole = Literal["USER", "RESEARCHER"]
AllRole = Literal["USER", "RESEARCHER", "ADMIN"]


def _validate_strong_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if not re.search(r"[A-Z]", password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not re.search(r"\d", password):
        raise ValueError("Password must include at least one digit.")
    return password


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    phone: Optional[str] = Field(default=None, max_length=30)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)
    role: PublicRole = Field(default="USER", description="Public registration allows USER or RESEARCHER only")
    accept_terms: bool = Field(..., description="Must accept terms and conditions")

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        name = v.strip()
        if len(name) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return name

    @field_validator("password")
    @classmethod
    def check_password(cls, v: str) -> str:
        return _validate_strong_password(v)

    @field_validator("accept_terms")
    @classmethod
    def check_terms(cls, v: bool) -> bool:
        if not v:
            raise ValueError("You must accept the Terms and Conditions to register.")
        return v

    @field_validator("confirm_password")
    @classmethod
    def check_confirm(cls, v: str, info) -> str:
        pwd = info.data.get("password")
        if pwd is not None and v != pwd:
            raise ValueError("Passwords do not match.")
        return v


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_pwd(cls, v: str) -> str:
        return _validate_strong_password(v)

    @field_validator("confirm_password")
    @classmethod
    def check_match(cls, v: str, info) -> str:
        pwd = info.data.get("new_password")
        if pwd is not None and v != pwd:
            raise ValueError("Passwords do not match.")
        return v


class UserPublic(BaseModel):
    id: str
    full_name: str
    email: EmailStr
    phone: Optional[str] = None
    role: AllRole
    is_active: bool = True
    avatar_url: Optional[str] = None
    created_at: str
    updated_at: Optional[str] = None
    last_login_at: Optional[str] = None


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


class ProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    phone: Optional[str] = Field(default=None, max_length=30)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_new_pwd(cls, v: str) -> str:
        return _validate_strong_password(v)

    @field_validator("confirm_password")
    @classmethod
    def check_confirm_match(cls, v: str, info) -> str:
        pwd = info.data.get("new_password")
        if pwd is not None and v != pwd:
            raise ValueError("New passwords do not match.")
        return v


class AdminRoleUpdateRequest(BaseModel):
    role: AllRole


class AdminStatusUpdateRequest(BaseModel):
    is_active: bool


class AdminUsersListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    users: List[UserPublic]


class AdminStatisticsResponse(BaseModel):
    total_users: int
    active_users: int
    inactive_users: int
    admin_count: int
    researcher_count: int
    standard_user_count: int
    total_analyses: int
    analyses_by_modality: Dict[str, int]
    recent_registrations: List[UserPublic]
    system_status: str
    database_engine: str
    active_models: int
    total_models: int
