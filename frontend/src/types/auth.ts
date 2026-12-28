export type UserRole = 'USER' | 'RESEARCHER' | 'ADMIN';

export interface UserPublic {
  id: string;
  full_name: string;
  email: string;
  phone?: string | null;
  role: UserRole;
  is_active: boolean;
  avatar_url?: string | null;
  created_at: string;
  updated_at?: string | null;
  last_login_at?: string | null;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserPublic;
}

export interface RegisterPayload {
  full_name: string;
  email: string;
  phone?: string;
  password: string;
  confirm_password: string;
  role: 'USER' | 'RESEARCHER';
  accept_terms: boolean;
}

export interface ForgotPasswordResponse {
  status: string;
  email_configured: boolean;
  message: string;
  configuration_note?: string;
  dev_reset_token?: string;
  dev_reset_link?: string;
}

export interface AdminUsersListResponse {
  total: number;
  page: number;
  page_size: number;
  users: UserPublic[];
}

export interface AdminStatisticsResponse {
  total_users: number;
  active_users: number;
  inactive_users: number;
  admin_count: number;
  researcher_count: number;
  standard_user_count: number;
  total_analyses: number;
  analyses_by_modality: Record<string, number>;
  recent_registrations: UserPublic[];
  system_status: string;
  database_engine: string;
  active_models: number;
  total_models: number;
}

export interface PrivateHistoryRecord {
  id: string;
  timestamp: string;
  modality: string;
  analysis_type?: string;
  model_name: string;
  model_version?: string;
  filename: string;
  prediction?: string | null;
  confidence?: number | null;
  risk_tier?: string | null;
  status: string;
  has_preview?: boolean;
  user_id?: string | null;
}

export interface PrivateHistoryResponse {
  total: number;
  skip: number;
  limit: number;
  records: PrivateHistoryRecord[];
}
