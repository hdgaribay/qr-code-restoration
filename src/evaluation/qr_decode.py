"""Shared payload loading and decoding for glare evaluations."""

import csv


def load_expected_payloads(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {row["qr_id"]: row["payload"] for row in csv.DictReader(file)}


def decode_payload(decoder, image):
    payload, _, _ = decoder.detectAndDecode(image)
    return payload
