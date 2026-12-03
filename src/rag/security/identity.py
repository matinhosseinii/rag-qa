from typing import Any

import jwt
from pydantic import ValidationError

from rag.config import Settings, get_settings
from rag.mock_kb.models import IdentityClaims, VerifiedIdentity


class IdentityVerificationError(Exception):
    """The identity assertion is invalid and must not be trusted."""


class IdentityVerifier:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def verify(self, token: str) -> VerifiedIdentity:
        if not token:
            raise IdentityVerificationError("Identity assertion is missing")

        try:
            payload: dict[str, Any] = jwt.decode(
                token,
                self._settings.identity_jwt_secret.get_secret_value(),
                algorithms=[self._settings.identity_jwt_algorithm],
                issuer=self._settings.identity_jwt_issuer,
                audience=self._settings.identity_jwt_audience,
                leeway=self._settings.identity_jwt_leeway_seconds,
                options={
                    "require": ["sub", "iss", "aud", "exp", "iat", "jti"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )
            claims = IdentityClaims.model_validate(payload)
        except (jwt.PyJWTError, ValidationError, ValueError, TypeError) as exc:
            raise IdentityVerificationError("Identity assertion is invalid") from exc

        if claims.exp - claims.iat > self._settings.identity_jwt_max_lifetime_seconds:
            raise IdentityVerificationError("Identity assertion lifetime is too long")

        return VerifiedIdentity(user_id=claims.sub)
