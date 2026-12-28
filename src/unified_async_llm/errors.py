"""Mensajes de error acotados para fallas comunes de los proveedores."""

from typing import Literal

ErrorKind = Literal["rate_limit", "connection", "provider"]


def controlled_error(provider: str, kind: ErrorKind) -> str:
    """Devuelve un mensaje útil sin exponer detalles internos de la API."""

    if kind == "rate_limit":
        return f"Error controlado ({provider}): se alcanzó el límite de solicitudes."
    if kind == "connection":
        return f"Error controlado ({provider}): no se pudo conectar con el proveedor."
    return f"Error controlado ({provider}): el proveedor rechazó la solicitud."
