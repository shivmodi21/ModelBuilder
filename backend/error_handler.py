from fastapi import HTTPException


def api_error(
    status_code: int,
    code: str,
    title: str,
    message: str,
    details=None,
):
    raise HTTPException(
        status_code=status_code,
        detail={
            "success": False,
            "error": {
                "code": code,
                "title": title,
                "message": message,
                "details": details,
            },
        },
    )


def storage_api_error(
    *,
    code: str,
    title: str,
    error: Exception,
    status_code: int = 500,
):
    """Map MongoDB/filesystem storage failures to the standard API error shape."""
    message = str(error).strip() or title
    api_error(
        status_code=status_code,
        code=code,
        title=title,
        message=message,
    )