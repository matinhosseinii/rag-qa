from datetime import UTC, datetime, timedelta

import jwt
import pytest

from rag.config import Settings
from rag.security.identity import IdentityVerificationError, IdentityVerifier

SECRET = "identity-secret-at-least-32-characters"
USER_ID = "66666666-6666-4666-8666-666666666666"


def settings() -> Settings:
    return Settings(
        _env_file=None,
        postgres_host="db",
        postgres_database="rag",
        postgres_user="rag",
        postgres_password="secret",
        mock_kb_base_url="http://mock-kb.test",
        mock_kb_service_token="service-secret-at-least-32-characters",
        mock_kb_allow_insecure_http=True,
        identity_jwt_secret=SECRET,
        identity_jwt_issuer="mock-kb-bff",
        identity_jwt_audience="secure-rag",
        identity_jwt_leeway_seconds=0,
    )


def token(**overrides: object) -> str:
    now = datetime.now(UTC)
    claims: dict[str, object] = {
        "sub": USER_ID,
        "iss": "mock-kb-bff",
        "aud": "secure-rag",
        "iat": now,
        "exp": now + timedelta(seconds=60),
        "jti": "assertion-1",
        "roles": ["admin"],
    }
    claims.update(overrides)
    return jwt.encode(claims, SECRET, algorithm="HS256")


def test_valid_identity_extracts_only_user_id() -> None:
    identity = IdentityVerifier(settings()).verify(token())

    assert str(identity.user_id) == USER_ID


@pytest.mark.parametrize(
    "assertion",
    [
        lambda: "not-a-jwt",
        lambda: jwt.encode(
            {
                "sub": USER_ID,
                "iss": "mock-kb-bff",
                "aud": "secure-rag",
                "iat": datetime.now(UTC),
                "exp": datetime.now(UTC) + timedelta(seconds=60),
                "jti": "assertion-1",
            },
            "forged-secret-that-is-at-least-32-chars",
            algorithm="HS256",
        ),
        lambda: token(exp=datetime.now(UTC) - timedelta(seconds=1)),
        lambda: token(iss="wrong-issuer"),
        lambda: token(aud="wrong-audience"),
    ],
)
def test_invalid_identity_assertions_are_rejected(assertion) -> None:
    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(assertion())


def test_missing_required_claim_is_rejected() -> None:
    now = datetime.now(UTC)
    assertion = jwt.encode(
        {
            "sub": USER_ID,
            "iss": "mock-kb-bff",
            "aud": "secure-rag",
            "iat": now,
            "exp": now + timedelta(seconds=60),
        },
        SECRET,
        algorithm="HS256",
    )

    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(assertion)


def test_excessive_assertion_lifetime_is_rejected() -> None:
    now = datetime.now(UTC)
    assertion = token(iat=now, exp=now + timedelta(seconds=61))

    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(assertion)


def test_future_issued_at_is_rejected() -> None:
    future = datetime.now(UTC) + timedelta(seconds=30)

    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(
            token(iat=future, exp=future + timedelta(seconds=30))
        )


@pytest.mark.parametrize("algorithm", ["HS384", "none"])
def test_unapproved_algorithms_are_rejected(algorithm: str) -> None:
    claims = jwt.decode(token(), options={"verify_signature": False})
    key = SECRET if algorithm == "HS384" else ""
    assertion = jwt.encode(claims, key, algorithm=algorithm)

    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(assertion)


def test_invalid_uuid_subject_is_rejected() -> None:
    with pytest.raises(IdentityVerificationError):
        IdentityVerifier(settings()).verify(token(sub="browser-supplied-user"))
