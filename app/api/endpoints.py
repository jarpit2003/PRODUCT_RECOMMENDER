from fastapi import APIRouter, HTTPException
from app.schemas import QueryReq, Product
from typing import List
from app.models.recommender import get_recommendations, get_product_by_id

router = APIRouter()

@router.post("/recommend", response_model=List[Product])
async def recommend(req: QueryReq):
    try:
        results = get_recommendations(req.query, req.top_k)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/product/{product_id}", response_model=Product)
async def product_detail(product_id: str):
    p = get_product_by_id(product_id)
    if not p:
        raise HTTPException(status_code=404, detail="Product not found")
    return p
