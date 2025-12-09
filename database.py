from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.sql import func

# --------- Database configuration ---------

# We will use a simple SQLite file called users.db in the project folder
DATABASE_URL = "sqlite:///./users.db"

# Create the SQLAlchemy engine
#bridge/connection between Python and the database file
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}  # needed for SQLite + FastAPI
)

# Create a SessionLocal class for creating DB sessions
#SessionLocal() creates a new connection window to the database
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class that our ORM models will inherit from
#base is the parent class from which all database tables are created
Base = declarative_base()


# --------- User model (table definition) ---------

class User(Base):
    __tablename__ = "users"  # table name in the SQLite database

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(String, default="user")  # "user" or "admin" or "super admin"
    is_active = Column(Boolean, default=True)

class Log(Base):
    __tablename__ = "logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    username = Column(String, nullable=True)   # who did it
    action = Column(String, nullable=False)    # short name of action
    details = Column(String, nullable=True)    # optional extra info
