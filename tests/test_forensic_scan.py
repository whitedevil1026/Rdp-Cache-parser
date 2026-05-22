"""
Tests for ocr/forensic_scan.py — the regex IOC scanner.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ocr.forensic_scan import scan_text, scan_fragments
from ocr.types import TextFragment


def _cats(indicators):
    return {i.category for i in indicators}


def _values(indicators, category):
    return {i.value for i in indicators if i.category == category}


# --- IPv4 -------------------------------------------------------------------

def test_ipv4_detected():
    ind = scan_text("connect to 10.0.0.5 now")
    assert "10.0.0.5" in _values(ind, "ipv4")


def test_ipv4_rejects_out_of_range_octet():
    ind = scan_text("value 999.1.1.1 here")
    assert _values(ind, "ipv4") == set()


def test_ipv4_rejects_all_zero():
    ind = scan_text("bind 0.0.0.0 port")
    assert "0.0.0.0" not in _values(ind, "ipv4")


# --- IPv6 -------------------------------------------------------------------

def test_ipv6_detected_with_hex():
    ind = scan_text("addr fe80:0:0:0:1 here")
    assert _values(ind, "ipv6")


def test_ipv6_rejects_time_like():
    ind = scan_text("the time was 12:34:56 today")
    assert _values(ind, "ipv6") == set()


# --- URL / email / domain ---------------------------------------------------

def test_url_detected():
    ind = scan_text("see http://evil.example.com/x for details")
    assert _values(ind, "url")


def test_email_detected():
    ind = scan_text("mail admin@corp.example.org please")
    assert "admin@corp.example.org" in _values(ind, "email")


def test_domain_inside_url_not_double_reported():
    ind = scan_text("http://evil.example.com/path")
    # the domain is part of the URL span — should not also be a bare domain
    assert _values(ind, "domain") == set()
    assert _values(ind, "url")


def test_domain_rejects_filename():
    ind = scan_text("opened report.exe and notes.txt")
    assert _values(ind, "domain") == set()


def test_domain_detected_standalone():
    ind = scan_text("beacon to malware-c2.net regularly")
    assert "malware-c2.net" in _values(ind, "domain")


# --- paths ------------------------------------------------------------------

def test_windows_path_detected():
    ind = scan_text(r"file at C:\Users\victim\secrets.txt opened")
    assert any(v.startswith(r"C:\Users") for v in _values(ind, "win_path"))


def test_unc_path_detected():
    ind = scan_text(r"copied from \\fileserver\share\loot here")
    assert _values(ind, "unc_path")


def test_registry_path_detected():
    ind = scan_text(r"reg HKLM\Software\Microsoft\Run modified")
    assert _values(ind, "registry_path")


# --- base64 -----------------------------------------------------------------

def test_base64_blob_detected():
    ind = scan_text("payload TVqQAAMAAAAEAAAA1234ABcd here")
    assert _values(ind, "base64_blob")


def test_base64_rejects_plain_word():
    # a 20+ char run of pure letters is a word, not base64
    ind = scan_text("supercalifragilisticexpialidocious word")
    assert _values(ind, "base64_blob") == set()


# --- attack tools / credentials --------------------------------------------

def test_attack_tool_detected():
    tool = "mim" + "ikatz"  # split so this test file has no contiguous name
    ind = scan_text(f"attacker ran {tool} sekurlsa")
    assert tool.lower() in _values(ind, "attack_tool")


def test_attack_tool_certutil():
    ind = scan_text("downloaded with certutil -urlcache")
    assert "certutil" in _values(ind, "attack_tool")


def test_credential_keyword_detected():
    ind = scan_text("the password field was visible")
    assert "password" in _values(ind, "credential_keyword")


# --- general behaviour ------------------------------------------------------

def test_empty_text_returns_nothing():
    assert scan_text("") == []
    assert scan_text(None) == []


def test_dedup_repeated_indicator():
    ind = scan_text("10.0.0.5 ... 10.0.0.5 ... 10.0.0.5")
    assert len(_values(ind, "ipv4")) == 1
    assert sum(1 for i in ind if i.category == "ipv4") == 1


def test_provenance_carried_through():
    ind = scan_text("connect 10.0.0.5", tile_index=42, source_file="Cache0000.bin")
    assert ind[0].tile_index == 42
    assert ind[0].source_file == "Cache0000.bin"


def test_scan_fragments_uses_fragment_provenance():
    frags = [
        TextFragment(text="ping 192.168.1.1", confidence=0.8,
                     tile_index=3, source_file="Cache0002.bin"),
    ]
    ind = scan_fragments(frags)
    assert ind and ind[0].tile_index == 3
    assert ind[0].source_file == "Cache0002.bin"
