from sqlalchemy import Column,Integer,String,Enum,Text,DateTime,ForeignKey
from sqlalchemy.sql import func
from backend.db import Base
from backend.services.document_status import DOCUMENT_STATUS_INDEXING
import enum

class Role(str,enum.Enum):

    employee="employee"
    management="management"

class User(Base):

    __tablename__="users"

    id=Column(Integer,primary_key=True,index=True)

    employee_id=Column(String,unique=True)

    name=Column(String)

    username=Column(String,unique=True)

    email=Column(String,unique=True)

    phone=Column(String)

    password=Column(String)

    role=Column(Enum(Role))

    tenant_id=Column(String, default="default", nullable=False, index=True)

    portal_role=Column(String(50),nullable=False,default="employee")


class ChatHistory(Base):

    __tablename__="chat_history"

    id=Column(Integer,primary_key=True,index=True)

    user_id=Column(Integer,ForeignKey("users.id"),nullable=False,index=True)

    conversation_id=Column(String(120),nullable=True,index=True)

    conversation_title=Column(String(255),nullable=True)

    question=Column(Text,nullable=False)

    answer=Column(Text,nullable=False)

    document_name=Column(String(255))

    page_number=Column(Integer)

    created_at=Column(DateTime(timezone=True),server_default=func.now(),nullable=False)

    tenant_id=Column(String, default="default", nullable=False, index=True)


class Document(Base):

    __tablename__="policy_documents"

    id=Column(Integer,primary_key=True,index=True)

    filename=Column(String(255),unique=True,nullable=False,index=True)

    original_filename=Column(String(255),nullable=False,index=True)

    url=Column("supabase_url",Text)

    storage_backend=Column(String(50),nullable=False,default="supabase")

    local_source_path=Column(String(1024))

    uploaded_by=Column(Integer,ForeignKey("users.id"),nullable=True,index=True)

    document_type=Column(String(50),nullable=False,default="policy",index=True)

    file_size=Column(Integer,nullable=False,default=0)

    embedding_status=Column(String(50),nullable=False,default=DOCUMENT_STATUS_INDEXING,index=True)

    chunk_count=Column(Integer,nullable=False,default=0)

    embedding_model=Column(String(255))


    chunk_count=Column(Integer,nullable=False,default=0)

    embedding_model=Column(String(255))

    vector_collection=Column(String(255))

    upload_date=Column(DateTime(timezone=True),server_default=func.now(),nullable=False)

    last_processed=Column(DateTime(timezone=True))

    tenant_id=Column(String, default="default", nullable=False, index=True)

    document_hash=Column(String(64), nullable=True, index=True)  # SHA-256 of file for dedup


class HrRequest(Base):

    __tablename__="hr_requests"

    id=Column(Integer,primary_key=True,index=True)

    requester_id=Column(Integer,ForeignKey("users.id"),nullable=False,index=True)

    requester_name=Column(String(255),nullable=False,default="")

    requester_email=Column(String(255),nullable=True)

    subject=Column(String(500),nullable=False)

    description=Column(Text,nullable=True)

    priority=Column(String(50),nullable=False,default="medium")

    status=Column(String(50),nullable=False,default="open",index=True)

    created_at=Column(DateTime(timezone=True),server_default=func.now(),nullable=False)

    updated_at=Column(DateTime(timezone=True),server_default=func.now(),onupdate=func.now(),nullable=False)

    tenant_id=Column(String,default="default",nullable=False,index=True)


class HrReply(Base):

    __tablename__="hr_replies"

    id=Column(Integer,primary_key=True,index=True)

    request_id=Column(Integer,ForeignKey("hr_requests.id"),nullable=False,index=True)

    user_id=Column(Integer,ForeignKey("users.id"),nullable=False)

    user_name=Column(String(255),nullable=False,default="")

    user_role=Column(String(50),nullable=False,default="hr")

    message=Column(Text,nullable=False)

    created_at=Column(DateTime(timezone=True),server_default=func.now(),nullable=False)

