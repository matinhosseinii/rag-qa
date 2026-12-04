import hashlib

from rag import lexical


def test_persian_equivalence_and_technical_terms():
    assert lexical.tokens("كِتاب‌هاي ۱۲٣ HTTP_429 C++ foo.bar v1.12.6") == [
        "کتابهای", "123", "http_429", "c++", "foo.bar", "v1.12.6",
    ]
    assert lexical.encode("می‌رود ١٢") == lexical.encode("ميرود 12")


def test_stable_unsigned_hash():
    digest = hashlib.blake2s("شبکه".encode(), digest_size=4, person=b"ragfa001").digest()
    assert lexical.token_id("شبکه") == 1 + int.from_bytes(digest, "big") % (2**32 - 1)


def test_collision_merges_term_frequency(monkeypatch):
    monkeypatch.setattr(lexical, "token_id", lambda term: 7)
    mixed = lexical.encode("شبکه network")
    assert mixed == lexical.encode("شبکه شبکه")
    assert mixed.indices == [7]
    assert mixed.values[0] > lexical.encode("شبکه").values[0]


def test_empty_and_bounded_input():
    assert lexical.encode("…").indices == [0]
    assert lexical.encode("…", document=False).indices == []
    assert lexical.tokens("a" * 129) == []
    assert len(lexical.tokens("x " * 5000)) == lexical.MAX_TOKENS
