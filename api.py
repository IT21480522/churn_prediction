from fastapi import FastAPI, Depends, HTTPException, status, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional  # <- NEW
import pandas as pd
import joblib
from datetime import datetime

# NEW imports for auth & database
from sqlalchemy.orm import Session
from database import Base, engine, SessionLocal, User, Log
from auth import (
    get_password_hash,
    verify_password,
    create_access_token,
    SECRET_KEY,
    ALGORITHM,
)
from jose import JWTError, jwt

# ============================================================
# 1) Create DB tables (if they don't exist)
# ============================================================
Base.metadata.create_all(bind=engine)


# ============================================================
# 2) DB session dependency
# ============================================================
def get_db():
    """
    FastAPI dependency that provides a database session
    and makes sure it is closed after the request.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ============================================================
# 3) Initialize default users (super_admin, admin, user)
# ============================================================
def init_default_users():
    db = SessionLocal()
    try:
        # 1) Super admin (highest privilege)
        super_admin = db.query(User).filter(User.username == "superadmin").first()
        if not super_admin:
            super_admin_user = User(
                username="superadmin",
                hashed_password=get_password_hash("superadmin123"),
                role="super_admin",   # <-- important: exact string
                is_active=True
            )
            db.add(super_admin_user)
            print(">> Created default SUPER ADMIN user: superadmin / superadmin123")

        # 2) Normal admin
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            admin_user = User(
                username="admin",
                hashed_password=get_password_hash("admin123"),
                role="admin",
                is_active=True
            )
            db.add(admin_user)
            print(">> Created default admin user: admin / admin123")

        # 3) Regular user
        normal = db.query(User).filter(User.username == "user").first()
        if not normal:
            normal_user = User(
                username="user",
                hashed_password=get_password_hash("user123"),
                role="user",
                is_active=True
            )
            db.add(normal_user)
            print(">> Created default user: user / user123")

        db.commit()
    finally:
        db.close()


# ============================================================
# 4) Decode JWT and get current user
# ============================================================
def get_current_user(
    authorization: str = Header(None),
    db: Session = Depends(get_db)
) -> User:
    """
    1) Read 'Authorization' header: 'Bearer <token>'
    2) Decode JWT
    3) Find user in DB
    4) Return User object
    """
    if authorization is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header"
        )

    # Expect header like: "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format"
        )

    token = parts[1]

    try:
        # Decode the token
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        role: str = payload.get("role")

        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token missing subject",
            )

    except JWTError:
        # Any decode error = invalid token
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    # Find the user in DB
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    return user

def log_action(db: Session, username: str | None, action: str, details: str | None = None):
    """
    Insert a row into the logs table.
    """
    log = Log(
        username=username,
        action=action,
        details=details
    )
    db.add(log)
    db.commit()


# Call once at startup
init_default_users()


# ============================================================
# 5) Load ML model artifacts
# ============================================================
# Load the best model (your original Logistic Regression)
model = joblib.load("models/best_model.joblib")

# Load the scaler used during training
scaler = joblib.load("models/scaler.joblib")

# Load the list of feature columns (after get_dummies in training)
# Read the CSV using the header row, and take the only column ("0")
feature_columns = pd.read_csv("models/feature_columns.csv")["0"].tolist()


# ============================================================
# 6) Create FastAPI app + CORS
# ============================================================
app = FastAPI(title="Telco Customer Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # for development; you can restrict later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 7) Pydantic models (request bodies)
# ============================================================
class CustomerInput(BaseModel):
    tenure_months: int
    monthly_charges: float
    total_charges: float

    gender: str                      # "Male" / "Female"
    senior_citizen: str              # "Yes" / "No"
    partner: str                     # "Yes" / "No"
    dependents: str                  # "Yes" / "No"
    phone_service: str               # "Yes" / "No"
    multiple_lines: str              # "No" / "Yes" / "No phone service"
    internet_service: str            # "DSL" / "Fiber optic" / "No"
    online_security: str             # "Yes" / "No" / "No internet service"
    online_backup: str               # same pattern
    device_protection: str           # same pattern
    tech_support: str                # same pattern
    streaming_tv: str                # "Yes" / "No" / "No internet service"
    streaming_movies: str            # same
    contract: str                    # "Month-to-month" / "One year" / "Two year"
    paperless_billing: str           # "Yes" / "No"
    payment_method: str              # must match dataset values exactly


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterUserInput(BaseModel):
    username: str
    password: str
    role: str = "user"   # allowed: "user" or "admin" (not super_admin via API)


# NEW: output model for listing users
class UserOut(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool

    class Config:
        orm_mode = True

# NEW: Log output model (pydantic v2-friendly)
class LogOut(BaseModel):
    id: int
    timestamp: datetime
    username: Optional[str] = None
    action: str
    details: Optional[str] = None

    # For Pydantic v2: allow reading from ORM objects
    model_config = {"from_attributes": True}


# ============================================================
# 8) Health check
# ============================================================
@app.get("/")
def root():
    return {"message": "Telco Churn Prediction API is running"}


# ============================================================
# 9) Login endpoint
# ============================================================
@app.post("/login")
def login(data: LoginRequest, db: Session = Depends(get_db)):
    """
    1) Find user in the database by username
    2) Verify password using bcrypt
    3) If correct, return a JWT token + role
    """
    user = db.query(User).filter(User.username == data.username).first()

    if not user or not verify_password(data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

    access_token = create_access_token(
        data={"sub": user.username, "role": user.role}
    )

    # NEW: log login
    log_action(db, user.username, "login", "User logged in")

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "role": user.role
    }


# ============================================================
# 10) Register endpoint (admin + super_admin only)
# ============================================================
@app.post("/register")
def register_user(
    data: RegisterUserInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Create a new user account.

    - Allowed callers: admin, super_admin
    - They can create users with role = "user" or "admin"
    - No one can create a "super_admin" via this endpoint
    """
    # 🔒 0) Forbid creating super_admin via API
    if data.role == "super_admin":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot create a super admin via this endpoint"
        )

    # 1) Only allow admins OR super_admin to register users
    if current_user.role not in ("admin", "super_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins or super admins can create new users"
        )

    # 2) Check if username already exists
    existing = db.query(User).filter(User.username == data.username).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists"
        )

    # 3) Hash the password
    hashed_pw = get_password_hash(data.password)

    # 4) Create the new user object
    new_user = User(
        username=data.username,
        hashed_password=hashed_pw,
        role=data.role,
        is_active=True
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    # NEW: log user creation
    log_action(
        db,
        current_user.username,
        "create_user",
        f'Created user "{new_user.username}" with role "{new_user.role}"'
    )

    return {
        "message": "User created successfully",
        "username": new_user.username,
        "role": new_user.role
    }


# ============================================================
# 10.5) List users endpoint (admin + super_admin only)
# ============================================================
@app.get("/users", response_model=List[UserOut])
def list_users(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Return a list of all users (id, username, role, is_active).

    - Only admins and super_admins can access this.
    """
    if current_user.role not in ("admin", "super_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins or super admins can view users"
        )

    users = db.query(User).all()
    return users

@app.get("/logs", response_model=List[LogOut])
def get_logs(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Return recent system logs.

    - Only super_admin can access this.
    """
    if current_user.role != "super_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only super admins can view system logs"
        )

    # Get newest first (you can limit number if needed)
    logs = db.query(Log).order_by(Log.timestamp.desc()).all()
    return logs

# ============================================================
# 11) Delete user endpoint with role rules
# ============================================================
@app.delete("/users/{user_id}")
def delete_user(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Delete a user by ID with role-based rules:

    - super_admin:
        * can delete admins and users
        * cannot delete another super_admin
        * cannot delete themselves
    - admin:
        * can delete users only
        * cannot delete admins or super_admins
        * cannot delete themselves
    - user:
        * cannot delete anyone
    """
    # 1) Find the target user
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    # 2) Prevent deleting yourself
    if current_user.id == target.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot delete your own account"
        )

    # 3) Role-based checks
    if current_user.role == "super_admin":
        # super_admin cannot delete another super_admin
        if target.role == "super_admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Super admin cannot delete another super admin"
            )
        # else allowed (admin or user)
    elif current_user.role == "admin":
        # admins can delete only normal users
        if target.role != "user":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admins can only delete normal users"
            )
    else:
        # normal users cannot delete anyone
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to delete users"
        )

    # 4) Perform deletion
    deleted_username = target.username
    db.delete(target)
    db.commit()
    
    # NEW: log user deletion
    log_action(
        db,
        current_user.username,
        "delete_user",
        f'Deleted user "{deleted_username}" (role: {target.role})'
    )

    return {
        "message": "User deleted successfully",
        "deleted_username": deleted_username
    }


# ============================================================
# 12) Prediction endpoint (requires any logged-in user)
# ============================================================
@app.post("/predict")
def predict_churn(
    data: CustomerInput,
    current_user: User = Depends(get_current_user)
):
    try:
        # 1) Build raw one-row DataFrame (column names as in training BEFORE get_dummies)
        raw_dict = {
            "Tenure Months": [data.tenure_months],
            "Monthly Charges": [data.monthly_charges],
            "Total Charges": [data.total_charges],
            "Gender": [data.gender],
            "Senior Citizen": [data.senior_citizen],
            "Partner": [data.partner],
            "Dependents": [data.dependents],
            "Phone Service": [data.phone_service],
            "Multiple Lines": [data.multiple_lines],
            "Internet Service": [data.internet_service],
            "Online Security": [data.online_security],
            "Online Backup": [data.online_backup],
            "Device Protection": [data.device_protection],
            "Tech Support": [data.tech_support],
            "Streaming TV": [data.streaming_tv],
            "Streaming Movies": [data.streaming_movies],
            "Contract": [data.contract],
            "Paperless Billing": [data.paperless_billing],
            "Payment Method": [data.payment_method],
        }

        df_input = pd.DataFrame(raw_dict)
        print(">> df_input columns:", df_input.columns.tolist())

        # 2) One-hot encode exactly like training
        df_encoded = pd.get_dummies(df_input, drop_first=True)
        print(">> df_encoded columns (after get_dummies):", df_encoded.columns.tolist())
        print(">> len(feature_columns):", len(feature_columns))

        # 3) Ensure all training columns exist
        for col in feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0

        # 4) Reorder to match training
        df_encoded = df_encoded[feature_columns]
        print(">> df_encoded shape after align:", df_encoded.shape)

        # 5) Scale
        X_scaled = scaler.transform(df_encoded)
        print(">> X_scaled shape:", X_scaled.shape)

        # 6) Predict
        prob = model.predict_proba(X_scaled)[0, 1]
        pred = int(model.predict(X_scaled)[0])

        # NEW: log prediction
        log_action(
            db=current_user._sa_instance_state.session,  # OR pass db via dependency
            username=current_user.username,
            action="predict",
            details=f'Churn={pred}, prob={round(float(prob), 4)}'
        )

        return {
            "churn_prediction": "Churn" if pred == 1 else "Not Churn",
            "churn_probability": round(float(prob), 4)
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
