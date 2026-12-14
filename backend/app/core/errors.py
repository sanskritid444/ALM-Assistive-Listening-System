from fastapi import Request
from fastapi.responses import JSONResponse

class ApiError(Exception):
    """Every error the frontend sees has the same shape: {"error": {"code", "message"}}."""
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message

async def api_error_handler(_: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})

def not_implemented(name: str) -> ApiError:
    return ApiError(501, "not_implemented", f"{name} is part of the planned API but is not built yet.")
