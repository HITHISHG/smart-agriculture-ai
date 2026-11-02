"""
src/agentic/mcp_server.py
────────────────────────────────────────────────────────────────
Phase 5 – MCP (Model Context Protocol) Server

Exposes tool endpoints over a FastAPI sub-application.
The agent orchestrator calls these endpoints to interact with
the "physical" farm environment.

Endpoints:
  POST /mcp/tools/get_soil_moisture
  POST /mcp/tools/get_forecast
  POST /mcp/tools/adjust_irrigation
  POST /mcp/tools/alert_farmer
  POST /mcp/tools/get_crop_status
  POST /mcp/tools/apply_fertilizer
  POST /mcp/tools/apply_pest_control
  GET  /mcp/tools          – list all available tools
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from src.agentic.tools import call_tool, TOOL_REGISTRY

mcp_router = APIRouter(prefix="/mcp", tags=["MCP Server"])


# ── Generic tool-call endpoint ────────────────────────────────

class ToolCallRequest(BaseModel):
    tool_name: str       = Field(..., description="Name of the tool to invoke")
    parameters: dict     = Field(default_factory=dict)


class ToolCallResponse(BaseModel):
    tool_name: str
    result:    dict
    success:   bool
    error:     Optional[str] = None


@mcp_router.post("/call", response_model=ToolCallResponse)
async def generic_tool_call(req: ToolCallRequest) -> ToolCallResponse:
    """Generic endpoint: call any registered MCP tool by name."""
    try:
        result = call_tool(req.tool_name, **req.parameters)
        return ToolCallResponse(tool_name=req.tool_name, result=result, success=True)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error(f"MCP tool call failed: {exc}")
        return ToolCallResponse(
            tool_name=req.tool_name, result={}, success=False, error=str(exc)
        )


@mcp_router.get("/tools")
async def list_tools() -> dict:
    """List all available MCP tools with descriptions."""
    tools = {}
    for name, fn in TOOL_REGISTRY.items():
        import inspect
        sig    = inspect.signature(fn)
        params = {
            k: str(v.annotation)
            for k, v in sig.parameters.items()
            if k != "self"
        }
        tools[name] = {
            "description": (fn.__doc__ or "").strip().split("\n")[0],
            "parameters":  params,
        }
    return {"available_tools": tools, "count": len(tools)}


# ── Typed convenience endpoints ───────────────────────────────

class SoilMoistureRequest(BaseModel):
    farm_id:  int = 1
    depth_cm: int = 30


@mcp_router.post("/tools/get_soil_moisture")
async def tool_soil_moisture(req: SoilMoistureRequest) -> dict:
    return call_tool("get_soil_moisture", farm_id=req.farm_id, depth_cm=req.depth_cm)


class ForecastRequest(BaseModel):
    farm_id: int = 1
    days:    int = Field(7, ge=1, le=14)


@mcp_router.post("/tools/get_forecast")
async def tool_forecast(req: ForecastRequest) -> dict:
    return call_tool("get_forecast", farm_id=req.farm_id, days=req.days)


class IrrigationRequest(BaseModel):
    farm_id:       int   = 1
    amount_mm:     float = Field(30.0, ge=5, le=100)
    method:        str   = "drip"
    duration_hrs:  float = Field(3.0, ge=0.5, le=24)


@mcp_router.post("/tools/adjust_irrigation")
async def tool_irrigation(req: IrrigationRequest) -> dict:
    return call_tool(
        "adjust_irrigation",
        farm_id=req.farm_id,
        amount_mm=req.amount_mm,
        method=req.method,
        duration_hrs=req.duration_hrs,
    )


class AlertRequest(BaseModel):
    farm_id:  int  = 1
    message:  str
    priority: str  = "medium"


@mcp_router.post("/tools/alert_farmer")
async def tool_alert(req: AlertRequest) -> dict:
    return call_tool(
        "alert_farmer",
        farm_id=req.farm_id,
        message=req.message,
        priority=req.priority,
    )


class CropStatusRequest(BaseModel):
    farm_id:   int = 1
    crop_type: str = "Rice"


@mcp_router.post("/tools/get_crop_status")
async def tool_crop_status(req: CropStatusRequest) -> dict:
    return call_tool("get_crop_status", farm_id=req.farm_id, crop_type=req.crop_type)


class FertilizerRequest(BaseModel):
    farm_id:    int   = 1
    fertilizer: str   = "urea"
    rate_kg_ha: float = Field(60.0, ge=5, le=300)
    method:     str   = "broadcast"


@mcp_router.post("/tools/apply_fertilizer")
async def tool_fertilizer(req: FertilizerRequest) -> dict:
    return call_tool(
        "apply_fertilizer",
        farm_id=req.farm_id,
        fertilizer=req.fertilizer,
        rate_kg_ha=req.rate_kg_ha,
        method=req.method,
    )


class PestControlRequest(BaseModel):
    farm_id:      int   = 1
    treatment:    str   = "neem_oil_3pct"
    application:  str   = "foliar_spray"
    coverage_pct: float = Field(100.0, ge=0, le=100)


@mcp_router.post("/tools/apply_pest_control")
async def tool_pest_control(req: PestControlRequest) -> dict:
    return call_tool(
        "apply_pest_control",
        farm_id=req.farm_id,
        treatment=req.treatment,
        application=req.application,
        coverage_pct=req.coverage_pct,
    )
