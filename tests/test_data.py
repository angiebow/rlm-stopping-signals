import base64

from stopping_signals.data import BCP_CANARY, decrypt_string, _derive_key


def encrypt(text, password=BCP_CANARY):
    raw = text.encode()
    key = _derive_key(password, len(raw))
    return base64.b64encode(bytes(a ^ b for a, b in zip(raw, key))).decode()


def test_decrypt_round_trip_matches_card_method():
    assert decrypt_string(encrypt("Mbem, Cameroon")) == "Mbem, Cameroon"


def test_decrypt_long_text_uses_repeated_key():
    text = "x" * 200 + "end"
    assert decrypt_string(encrypt(text)) == text
