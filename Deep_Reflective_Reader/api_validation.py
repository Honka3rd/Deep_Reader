"""Opt-in HTTP validation boundary for requests with invalid Unicode.

Keep ordinary FastAPI validation responses unchanged. Never serialize the input
of a rejected request containing surrogate code points into an error response.
"""
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse


def _contains_surrogate(value: object) -> bool:
    if isinstance(value, str):
        return any(0xD800 <= ord(character) <= 0xDFFF for character in value)
    if isinstance(value, dict):
        return any(_contains_surrogate(key) or _contains_surrogate(item)
                   for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_surrogate(item) for item in value)
    return False


class UnicodeSafeValidationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request):
            try:
                return await handler(request)
            except RequestValidationError as error:
                if not (_contains_surrogate(error.body) or _contains_surrogate(error.errors())):
                    raise
                # A constant response avoids invalid input in loc/msg/ctx as well.
                return JSONResponse(status_code=422, content={"detail": [{
                    "type": "invalid_unicode", "loc": ["body"],
                    "msg": "Request contains invalid Unicode",
                }]})

        return guarded
