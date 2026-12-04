import logging


class RetrievalAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Uvicorn puts the request target, including its query string, at index 2.
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            path = args[2].partition("?")[0]
            if (path.rstrip("/").endswith(("/api/v1/retrieval/search", "/api/v1/qa/ask"))
                    or "/api/v1/conversations" in path or "/api/v1/admin/conversations" in path):
                record.args = (*args[:2], path, *args[3:])
        return True


_retrieval_access_filter = RetrievalAccessFilter()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # HTTP client request traces include upstream URLs, including user UUIDs.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").addFilter(_retrieval_access_filter)

