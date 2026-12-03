class MockKBError(Exception):
    """Base class for safe, typed Mock KB integration failures."""


class MockKBAuthenticationError(MockKBError):
    pass


class MockKBAuthorizationError(MockKBError):
    pass


class MockKBNotFoundError(MockKBError):
    pass


class MockKBValidationError(MockKBError):
    pass


class MockKBServiceUnavailableError(MockKBError):
    pass


class MockKBTimeoutError(MockKBError):
    pass


class MockKBMalformedResponseError(MockKBError):
    pass


class MockKBResponseTooLargeError(MockKBMalformedResponseError):
    pass


class MockKBPermissionResponseError(MockKBMalformedResponseError):
    """Permission response was incomplete or did not match the request."""
