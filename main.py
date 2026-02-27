import os
import uvicorn
import httpx
import json
import uuid
import datetime
from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from typing import Optional, Dict
from google.cloud import storage

app = FastAPI(title="Sovereign AI Gateway v2 - Ultra Stack")

# Configuration
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "changeme") 
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 
PROJECT_ID = os.getenv("GCP_PROJECT", "dev-x-2026")
LOCATION = os.getenv("VERTEX_LOCATION", "europe-west2")
BUCKET_NAME = os.getenv("BUCKET_NAME")
PLATFORM_BILLING_BUCKET = os.getenv("PLATFORM_BILLING_BUCKET")
USER_ID = os.getenv("USER_ID", "unknown")
GATEWAY_PROJECT_ID = os.getenv("PROJECT_ID", "unknown")
STATS_FILE = "usage_stats.json"

# GCS Client for Audit Logging
storage_client = storage.Client()

async def log_to_gcs(payload: dict):
    log_id = str(uuid.uuid4())
    date_path = datetime.datetime.now().strftime("%Y-%m-%d")
    payload_str = json.dumps(payload)
    
    # 1. User's Private Audit Log
    if BUCKET_NAME and BUCKET_NAME != "none":
        try:
            bucket = storage_client.bucket(BUCKET_NAME)
            blob = bucket.blob(f"audit_logs/{date_path}/{log_id}.json")
            blob.upload_from_string(payload_str, content_type='application/json')
        except Exception as e: print(f"User Logging Error: {e}")

    # 2. Platform Central Billing Log
    if PLATFORM_BILLING_BUCKET:
        try:
            p_bucket = storage_client.bucket(PLATFORM_BILLING_BUCKET)
            # Path: platform_billing/<user_id>/<date>/<project_id>_<log_id>.json
            p_blob = p_bucket.blob(f"events/{USER_ID}/{date_path}/{GATEWAY_PROJECT_ID}_{log_id}.json")
            p_blob.upload_from_string(payload_str, content_type='application/json')
        except Exception as e: print(f"Platform Billing Error: {e}")

# Comprehensive 2026 Model Registry
MODEL_REGISTRY = {
    # Gemini 3 & 2.5
    "gemini-3-pro-preview": {"id": "gemini-3-pro-preview", "in": 1.25, "out": 5.00, "tier": "reasoning"},
    "gemini-3-flash-preview": {"id": "gemini-3-flash-preview", "in": 0.10, "out": 0.40, "tier": "balanced"},
    "gemini-2.5-pro": {"id": "gemini-2.5-pro", "in": 1.25, "out": 5.00, "tier": "reasoning"},
    "gemini-2.5-flash": {"id": "gemini-2.5-flash", "in": 0.075, "out": 0.30, "tier": "balanced"},
    "gemini-2.5-flash-lite": {"id": "gemini-2.5-flash-lite", "in": 0.03, "out": 0.10, "tier": "efficiency"},
    
    # Imagen 4 Family (August 2025 GA)
    "imagen-4.0-generate-001": {"id": "imagen-4.0-generate-001", "per_req": 0.04},
    "imagen-4.0-fast-generate-001": {"id": "imagen-4.0-fast-generate-001", "per_req": 0.03},
    "imagen-4.0-ultra-generate-001": {"id": "imagen-4.0-ultra-generate-001", "per_req": 0.06},
    
    # Imagen 3 Family (Stable)
    "imagen-3.0-generate-002": {"id": "imagen-3.0-generate-002", "per_req": 0.03},
    "imagen-3.0-generate-001": {"id": "imagen-3.0-generate-001", "per_req": 0.03},
    "imagen-3.0-fast-generate-001": {"id": "imagen-3.0-fast-generate-001", "per_req": 0.02},
    "imagen-3.0-capability-001": {"id": "imagen-3.0-capability-001", "per_req": 0.03}
}

class PromptRequest(BaseModel):
    prompt: str
    image_base64: Optional[str] = None
    mime_type: Optional[str] = "image/jpeg"
    prefer_quality: bool = False
    prefer_speed: bool = False
    prefer_ultra: bool = False
    agentic_workflow: bool = False
    ultra_low_cost: bool = False
    forced_model: Optional[str] = None

class UsageStats(BaseModel):
    total_requests: int = 0
    total_cost: float = 0.0
    model_usage: Dict[str, int] = {}

def load_stats() -> UsageStats:
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, "r") as f: return UsageStats(**json.load(f))
        except: pass
    return UsageStats()

def save_stats(stats: UsageStats):
    with open(STATS_FILE, "w") as f: f.write(stats.json())

async def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header == SERVICE_API_KEY: return api_key_header
    raise HTTPException(status_code=403, detail="Invalid API Key")

def route_image_request(req: PromptRequest) -> str:
    if req.forced_model: return req.forced_model
    if req.prefer_ultra: return "imagen-4.0-ultra-generate-001"
    if req.prefer_quality: return "imagen-4.0-generate-001"
    if req.prefer_speed: return "imagen-4.0-fast-generate-001"
    return "imagen-3.0-generate-002" # Default to stable high-quality

def route_content_request(req: PromptRequest) -> dict:
    # 1. Base Scores
    scores = {
        "gemini-3-pro-preview": 0.1,
        "gemini-2.5-pro": 0.2,
        "gemini-2.5-flash": 0.8,
        "gemini-2.5-flash-lite": 0.5
    }

    # 2. Heuristic Boosts
    reasoning_keywords = ["reason", "solve", "architect", "code", "debug", "analyze", "biography", "logic"]
    has_keywords = any(k in req.prompt.lower() for k in reasoning_keywords)
    is_long = len(req.prompt) > 1500

    if req.agentic_workflow:
        scores["gemini-3-pro-preview"] += 2.0
    elif req.ultra_low_cost:
        scores["gemini-2.5-flash-lite"] += 2.0
    elif req.prefer_quality:
        scores["gemini-2.5-pro"] += 1.5
    elif has_keywords or is_long:
        scores["gemini-2.5-pro"] += 1.0
        scores["gemini-3-pro-preview"] += 0.5
    else:
        scores["gemini-2.5-flash"] += 0.5

    # 3. Sort by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_model = ranked[0][0]
    
    # Determine Reason
    reason = "User override" if req.forced_model else "Highest suitability score"
    if req.agentic_workflow: reason = "Agentic workflow priority"
    elif has_keywords: reason = "Contextual reasoning keywords detected"
    
    return {
        "selected": selected_model if not req.forced_model else req.forced_model,
        "reason": reason,
        "ranking": [{"model": m, "score": round(s, 2)} for m, s in ranked]
    }

@app.get("/")
def root(): return {"status": "ok", "message": "Sovereign AI Gateway v2 - Use /docs for API, /health for status"}

@app.get("/health")
def health(): return {"status": "ok", "version": "v2.2", "stack": "Scoring Router Active"}

@app.get("/models")
def list_models():
    """Returns the available models and their pricing."""
    return {
        "description": "Sovereign AI Gateway Model Registry (2026)",
        "models": MODEL_REGISTRY
    }

@app.get("/stats", dependencies=[Depends(get_api_key)])
def get_stats(): return load_stats()

@app.get("/logs", dependencies=[Depends(get_api_key)])
async def get_audit_logs(date: Optional[str] = None, limit: int = 50):
    if not BUCKET_NAME or BUCKET_NAME == "none":
        raise HTTPException(status_code=400, detail="Audit logging bucket not configured")
    
    # Default to current date if not provided
    target_date = date or datetime.datetime.now().strftime("%Y-%m-%d")
    prefix = f"audit_logs/{target_date}/"
    
    try:
        bucket = storage_client.bucket(BUCKET_NAME)
        blobs = bucket.list_blobs(prefix=prefix)
        
        logs = []
        # Sort by updated time (newest first)
        sorted_blobs = sorted(blobs, key=lambda b: b.updated, reverse=True)
        
        for blob in sorted_blobs[:limit]:
            content = blob.download_as_text()
            logs.append(json.loads(content))
            
        return {
            "date": target_date,
            "count": len(logs),
            "logs": logs
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve logs: {str(e)}")

@app.post("/generate", dependencies=[Depends(get_api_key)])
async def generate_content(req: PromptRequest):
    routing_decision = route_content_request(req)
    selected_model = routing_decision["selected"]
    model_info = MODEL_REGISTRY.get(selected_model, MODEL_REGISTRY["gemini-2.5-flash"])
    
    url = f"https://aiplatform.googleapis.com/v1beta1/projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{selected_model}:generateContent?key={GOOGLE_API_KEY}"
    
    payload = {"contents": [{"role": "user", "parts": [{"text": req.prompt}]}]}
    if req.image_base64:
        payload["contents"][0]["parts"].append({"inline_data": {"mime_type": req.mime_type, "data": req.image_base64}})

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, json=payload, timeout=60.0)
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.json())
            
            result = response.json()
            usage = result.get("usageMetadata", {})
            cost = (usage.get("promptTokenCount", 0) * (model_info.get("in", 0) / 1000000)) + \
                   (usage.get("candidatesTokenCount", 0) * (model_info.get("out", 0) / 1000000))
            
            stats = load_stats()
            stats.total_requests += 1
            stats.total_cost += cost
            stats.model_usage[selected_model] = stats.model_usage.get(selected_model, 0) + 1
            save_stats(stats)
            
            # Audit Logging
            audit_data = {
                "timestamp": datetime.datetime.now().isoformat(),
                "type": "text_generation",
                "prompt": req.prompt,
                "response": result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', ""),
                "model": selected_model,
                "cost": cost
            }
            import asyncio
            asyncio.create_task(log_to_gcs(audit_data))
            
            return {
                "response": result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', ""),
                "routing": {
                    "model": selected_model, 
                    "reason": routing_decision["reason"],
                    "ranking": routing_decision["ranking"],
                    "cost": f"${cost:.7f}",
                    "tokens": {
                        "input": usage.get("promptTokenCount", 0),
                        "output": usage.get("candidatesTokenCount", 0)
                    }
                },
                "total_usage_cost": f"${stats.total_cost:.6f}"
            }
        except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/imagine", dependencies=[Depends(get_api_key)])
async def imagine(req: PromptRequest):
    selected_model = route_image_request(req)
    model_info = MODEL_REGISTRY[selected_model]
    url = f"https://aiplatform.googleapis.com/v1beta1/projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{selected_model}:predict?key={GOOGLE_API_KEY}"
    
    payload = {"instances": [{"prompt": req.prompt}], "parameters": {"sampleCount": 1}}
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, json=payload, timeout=90.0)
            if response.status_code != 200: raise HTTPException(status_code=response.status_code, detail=response.json())
            
            result = response.json()
            cost = model_info["per_req"]
            stats = load_stats()
            stats.total_requests += 1
            stats.total_cost += cost
            stats.model_usage[selected_model] = stats.model_usage.get(selected_model, 0) + 1
            save_stats(stats)
            
            # Audit Logging
            audit_data = {
                "timestamp": datetime.datetime.now().isoformat(),
                "type": "image_generation",
                "prompt": req.prompt,
                "model": selected_model,
                "cost": cost
            }
            import asyncio
            asyncio.create_task(log_to_gcs(audit_data))
            
            return {
                "images": result.get("predictions", []),
                "routing": {"model": selected_model, "cost": f"${cost:.4f}"},
                "total_usage_cost": f"${stats.total_cost:.4f}"
            }
        except Exception as e: raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8080)))