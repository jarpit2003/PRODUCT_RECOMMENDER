from pydantic import BaseModel
from typing import List, Optional, Any

class QueryReq(BaseModel):
    query: str
    top_k: int = 6

class Product(BaseModel):
    uniq_id: str
    title: str
    price: Optional[float] = None
    description: Optional[str] = None
    images: Optional[List[str]] = []
    metadata: Optional[dict] = {}
