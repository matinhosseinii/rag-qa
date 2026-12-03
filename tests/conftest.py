import os


TEST_SETTINGS = {
    "RAG_POSTGRES_HOST": "localhost",
    "RAG_POSTGRES_DATABASE": "rag_test",
    "RAG_POSTGRES_USER": "rag_test",
    "RAG_POSTGRES_PASSWORD": "test-only-password",
}

for name, value in TEST_SETTINGS.items():
    os.environ.setdefault(name, value)
