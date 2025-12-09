from datetime import datetime, timedelta
from typing import Optional

from jose import jwt, JWTError
from passlib.context import CryptContext

# =========================
# Password hashing settings
# =========================

# This object will handle hashing and verifying passwords using bcrypt
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def get_password_hash(password: str) -> str:
    """
    Take a plain-text password (e.g. 'admin123')
    and return a hashed version that we can store in the database.
    """
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Check if a plain-text password matches the hashed password.
    Returns True if correct, False otherwise.
    """
    return pwd_context.verify(plain_password, hashed_password)


# =========================
# JWT token settings
# =========================

# In a real app, keep this secret somewhere safe (env variable).
SECRET_KEY = "super-secret-key-change-this"   # <-- you can change this to any random string
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30  # token validity time


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create a JWT (JSON Web Token) containing the data we pass in.
    Typically we pass: {"sub": username, "role": user_role}
    """
    to_encode = data.copy()

    # Set expiry time
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    # 'exp' claim is standard field for token expiration
    to_encode.update({"exp": expire})

    # Create the encoded JWT string
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt
