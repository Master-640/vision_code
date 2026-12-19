"""Localhost TLS 1.3 mutual-authentication experiment for GlassID.

Protocol: docs/02_软件与算法/prereg_emergency_20261217.md. All private keys are disposable
test credentials generated into the output directory; this is not production
PKI or a glasses/device-cloud link.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import os
import random
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ROOT = Path(__file__).resolve().parents[2]
HEADER = struct.Struct("!I")
MAX_FRAME = 8 * 1024 * 1024
READY = b"GLASSID_MTLS_READY_V1"
PING = b"PING"
PONG = b"PONG"
CLOSE = b"CLOSE"
VALID_SESSIONS = 30
NEG_ATTEMPTS = 5
ECHO_BYTES = 4 * 1024 * 1024


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def send_frame(sock: socket.socket | ssl.SSLSocket, payload: bytes) -> None:
    if len(payload) > MAX_FRAME:
        raise ValueError("frame too large")
    sock.sendall(HEADER.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket | ssl.SSLSocket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        data = sock.recv(size - len(chunks))
        if not data:
            raise EOFError("peer closed during frame")
        chunks.extend(data)
    return bytes(chunks)


def recv_frame(sock: socket.socket | ssl.SSLSocket) -> bytes:
    length = HEADER.unpack(_recv_exact(sock, HEADER.size))[0]
    if length > MAX_FRAME:
        raise ValueError(f"frame too large: {length}")
    return _recv_exact(sock, length)


def percentile_rows(values: list[float]) -> dict:
    import numpy as np

    a = np.asarray(values, dtype=np.float64)
    q = np.quantile(a, [0.5, 0.95, 0.99]) if len(a) else [float("nan")] * 3
    return {"n": len(a), "mean_ms": float(a.mean()) if len(a) else None,
            "p50_ms": float(q[0]), "p95_ms": float(q[1]), "p99_ms": float(q[2]),
            "min_ms": float(a.min()) if len(a) else None,
            "max_ms": float(a.max()) if len(a) else None}


def _write_key(path: Path, key) -> None:
    path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))


def generate_pki(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "GlassID Local Demo Root CA")])
    ca_cert = (
        x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
        .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                     key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, key_cert_sign=True, crl_sign=True,
                                     encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    _write_key(directory / "ca.key", ca_key)
    (directory / "ca.pem").write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    def leaf(name: str, issuer_key, issuer_cert, *, server: bool, ca: bool = False) -> x509.Certificate:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        builder = (
            x509.CertificateBuilder().subject_name(subject).issuer_name(issuer_cert.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=30))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                         key_encipherment=True, data_encipherment=False,
                                         key_agreement=False, key_cert_sign=False, crl_sign=False,
                                         encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.SERVER_AUTH if server else ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
                           critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        )
        if server:
            builder = builder.add_extension(x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False)
        return builder.sign(issuer_key, hashes.SHA256()), key

    server_cert, server_key = leaf("glassid-local-server", ca_key, ca_cert, server=True)
    client_cert, client_key = leaf("glassid-local-client", ca_key, ca_cert, server=False)
    (directory / "server.pem").write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    _write_key(directory / "server.key", server_key)
    (directory / "client.pem").write_bytes(client_cert.public_bytes(serialization.Encoding.PEM))
    _write_key(directory / "client.key", client_key)

    # A second, untrusted CA and a client certificate it signed are used only
    # for the negative authentication test.
    rogue_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rogue_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "GlassID Untrusted Test CA")])
    rogue_ca = (
        x509.CertificateBuilder().subject_name(rogue_name).issuer_name(rogue_name)
        .public_key(rogue_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                     key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, key_cert_sign=True, crl_sign=True,
                                     encipher_only=False, decipher_only=False), critical=True)
        .sign(rogue_key, hashes.SHA256())
    )
    (directory / "rogue_ca.pem").write_bytes(rogue_ca.public_bytes(serialization.Encoding.PEM))
    _write_key(directory / "rogue_ca.key", rogue_key)
    rogue_cert, rogue_leaf_key = leaf("glassid-local-client-rogue", rogue_key, rogue_ca, server=False)
    (directory / "rogue_client.pem").write_bytes(rogue_cert.public_bytes(serialization.Encoding.PEM))
    _write_key(directory / "rogue_client.key", rogue_leaf_key)

    def info(cert: x509.Certificate, role: str) -> dict:
        return {"role": role,
                "subject": cert.subject.rfc4514_string(),
                "issuer": cert.issuer.rfc4514_string(),
                "sha256_fingerprint": cert.fingerprint(hashes.SHA256()).hex(),
                "not_before_utc": cert.not_valid_before_utc.isoformat(),
                "not_after_utc": cert.not_valid_after_utc.isoformat()}

    return {"created": now_iso(), "ca": str(directory / "ca.pem"), "server_cert": str(directory / "server.pem"),
            "server_key": str(directory / "server.key"), "client_cert": str(directory / "client.pem"),
            "client_key": str(directory / "client.key"),
            "rogue_client_cert": str(directory / "rogue_client.pem"),
            "rogue_client_key": str(directory / "rogue_client.key"),
            "certificates": [info(ca_cert, "local-demo-root-ca"), info(server_cert, "server"),
                             info(client_cert, "trusted-client"), info(rogue_cert, "untrusted-client")],
            "install_note": "disposable localhost demo keys; never trust or deploy these in production"}


def make_client_context(pki: dict, cert: str | None = "client") -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cafile=pki["ca"])
    if cert == "client":
        ctx.load_cert_chain(pki["client_cert"], pki["client_key"])
    elif cert == "rogue":
        ctx.load_cert_chain(pki["rogue_client_cert"], pki["rogue_client_key"])
    return ctx


def server_main(pki_dir: Path, port_file: Path, log_path: Path, max_connections: int) -> None:
    pki = generate_pki(pki_dir) if not (pki_dir / "server.pem").exists() else {
        "ca": str(pki_dir / "ca.pem"), "server_cert": str(pki_dir / "server.pem"),
        "server_key": str(pki_dir / "server.key")}
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.options |= ssl.OP_NO_TICKET
    ctx.load_cert_chain(pki["server_cert"], pki["server_key"])
    ctx.load_verify_locations(cafile=pki["ca"])
    ctx.verify_mode = ssl.CERT_REQUIRED
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(32)
    port = listener.getsockname()[1]
    temporary = port_file.with_suffix(".tmp")
    temporary.write_text(str(port), encoding="utf-8")
    os.replace(temporary, port_file)
    print(f"listening 127.0.0.1:{port} TLS1.3 mTLS", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        count = 0
        while not max_connections or count < max_connections:
            conn, address = listener.accept()
            count += 1
            entry = {"connection": count, "utc": now_iso(), "peer": list(address),
                     "handshake_ok": False, "exchange_complete": False, "status": "started"}
            tls = None
            try:
                conn.settimeout(5.0)
                tls = ctx.wrap_socket(conn, server_side=True)
                entry["handshake_ok"] = True
                cert = tls.getpeercert()
                entry["protocol"] = tls.version()
                entry["cipher"] = tls.cipher()[0] if tls.cipher() else None
                entry["client_subject"] = repr(cert.get("subject")) if cert else None
                der = tls.getpeercert(binary_form=True)
                entry["client_cert_sha256"] = hashlib.sha256(der).hexdigest() if der else None
                tls.settimeout(6.0)
                send_frame(tls, READY)
                message = recv_frame(tls)
                if message == PING:
                    send_frame(tls, PONG)
                    entry["ping_received"] = True
                    entry["exchange_complete"] = True
                    while True:
                        message = recv_frame(tls)
                        if message == CLOSE:
                            entry["status"] = "ok"
                            break
                        # Echo is the bidirectional throughput path.
                        send_frame(tls, message)
                        entry["echo_frames"] = entry.get("echo_frames", 0) + 1
                else:
                    entry["status"] = "unexpected_application_data"
            except Exception as exc:
                entry["error_type"] = type(exc).__name__
                entry["error_message"] = str(exc).replace("\n", " ")[:400]
                if entry["handshake_ok"]:
                    entry["status"] = "exchange_error"
                else:
                    entry["status"] = "handshake_rejected"
            finally:
                if tls is not None:
                    try:
                        tls.close()
                    except OSError:
                        pass
                else:
                    conn.close()
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                log.flush()
                print(json.dumps(entry, ensure_ascii=False), flush=True)
    listener.close()


def open_session(ctx: ssl.SSLContext, port: int, timeout: float = 5.0) -> tuple[ssl.SSLSocket, float]:
    raw = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    raw.settimeout(timeout)
    start = time.perf_counter_ns()
    try:
        tls = ctx.wrap_socket(raw, server_hostname="127.0.0.1")
    except Exception:
        raw.close()
        raise
    return tls, (time.perf_counter_ns() - start) / 1e6


def one_valid_session(ctx: ssl.SSLContext, port: int) -> dict:
    record = {"success": False}
    tls = None
    try:
        tls, handshake_ms = open_session(ctx, port)
        record["handshake_ms"] = handshake_ms
        record["protocol"] = tls.version()
        record["cipher"] = tls.cipher()[0] if tls.cipher() else None
        record["ready_ok"] = recv_frame(tls) == READY
        t0 = time.perf_counter_ns()
        send_frame(tls, PING)
        record["pong_ok"] = recv_frame(tls) == PONG
        record["roundtrip_ms"] = (time.perf_counter_ns() - t0) / 1e6
        send_frame(tls, CLOSE)
        record["success"] = bool(record["ready_ok"] and record["pong_ok"])
        return record
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc).replace("\n", " ")[:300]
        return record
    finally:
        if tls is not None:
            tls.close()


def attempt_expect_reject(ctx: ssl.SSLContext | None, port: int) -> dict:
    record = {"rejected": False, "tls_handshake_returned": False}
    tls = None
    try:
        if ctx is None:
            raw = socket.create_connection(("127.0.0.1", port), timeout=3)
            raw.sendall(b"GlassID plaintext probe PING\n")
            raw.settimeout(2.0)
            try:
                data = raw.recv(256)
                record["plaintext_reply_bytes"] = len(data)
                record["plaintext_reply_hex"] = data[:24].hex()
            except OSError as exc:
                record["client_error_type"] = type(exc).__name__
            raw.close()
            record["rejected"] = True  # no framed TLS READY/PONG was received
            return record
        tls, _ = open_session(ctx, port)
        record["tls_handshake_returned"] = True
        if recv_frame(tls) != READY:
            raise RuntimeError("unexpected READY")
        send_frame(tls, PING)
        if recv_frame(tls) == PONG:
            record["rejected"] = False
            return record
        raise RuntimeError("unexpected PONG")
    except Exception as exc:
        record["client_error_type"] = type(exc).__name__
        record["client_error_message"] = str(exc).replace("\n", " ")[:300]
        record["rejected"] = True
        return record
    finally:
        if tls is not None:
            tls.close()


def _tls_records(buffer: bytearray) -> list[bytes]:
    records = []
    while len(buffer) >= 5:
        length = int.from_bytes(buffer[3:5], "big")
        if length > 18432:
            raise ValueError(f"invalid TLS record length {length}")
        if len(buffer) < 5 + length:
            break
        records.append(bytes(buffer[:5 + length]))
        del buffer[:5 + length]
    return records


def tamper_attempt(target_port: int, ctx: ssl.SSLContext) -> tuple[dict, dict]:
    """Insert a one-shot loopback TCP proxy that corrupts the READY ciphertext."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    proxy_port = listener.getsockname()[1]
    proxy = {"app_data_tampered": False}

    def run_proxy() -> None:
        client = upstream = None
        client_finished_seen = threading.Event()
        try:
            client, _ = listener.accept()
            upstream = socket.create_connection(("127.0.0.1", target_port), timeout=5)
            client.settimeout(5)
            upstream.settimeout(5)

            def relay_client_to_server() -> None:
                buffer = bytearray()
                try:
                    while True:
                        data = client.recv(65536)
                        if not data:
                            break
                        buffer.extend(data)
                        for record in _tls_records(buffer):
                            upstream.sendall(record)
                            # TLS 1.3 client Finished has outer content type 23.
                            if record[0] == 23 and not client_finished_seen.is_set():
                                client_finished_seen.set()
                                proxy["client_finished_record_len"] = len(record)
                except OSError:
                    pass
                finally:
                    try:
                        upstream.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            threading.Thread(target=relay_client_to_server, daemon=True).start()
            buffer = bytearray()
            while True:
                data = upstream.recv(65536)
                if not data:
                    break
                buffer.extend(data)
                for record in _tls_records(buffer):
                    if client_finished_seen.is_set() and not proxy["app_data_tampered"] and record[0] == 23:
                        changed = bytearray(record)
                        changed[-1] ^= 0x01
                        proxy.update({"app_data_tampered": True, "outer_content_type": record[0],
                                      "record_len": len(record), "flipped_byte_from_record_end": 1,
                                      "xor_mask": 1})
                        record = bytes(changed)
                    client.sendall(record)
        except Exception as exc:
            proxy["proxy_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            for sock in (client, upstream, listener):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

    thread = threading.Thread(target=run_proxy, daemon=True)
    thread.start()
    tls = None
    observation: dict = {"rejected": False, "tls_handshake_returned": False}
    try:
        tls, _ = open_session(ctx, proxy_port, timeout=8)
        observation["tls_handshake_returned"] = True
        observation["protocol"] = tls.version()
        try:
            ready = recv_frame(tls)
            observation["ready_received"] = True
            send_frame(tls, PING)
            reply = recv_frame(tls)
            observation["pong_received"] = reply == PONG
            if reply == PONG:
                observation["rejected"] = False
            else:
                observation["rejected"] = True
        except Exception as exc:
            observation["client_error_type"] = type(exc).__name__
            observation["client_error_message"] = str(exc).replace("\n", " ")[:300]
            observation["rejected"] = True
    except Exception as exc:
        observation["client_error_type"] = type(exc).__name__
        observation["client_error_message"] = str(exc).replace("\n", " ")[:300]
        observation["rejected"] = True
    finally:
        if tls is not None:
            tls.close()
        thread.join(timeout=10)
        if thread.is_alive():
            proxy["proxy_thread_still_alive"] = True
    observation["tamper"] = proxy
    return observation, proxy


def run_experiment(pki_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite existing result: {out / 'results.json'}")
    pki = generate_pki(pki_dir)
    write_json(out / "certificates.json", pki)
    port_file = out / "server.port"
    events_file = out / "server_events.jsonl"
    stdout_file = out / "server_stdout.log"
    for path in (port_file, events_file, stdout_file):
        if path.exists():
            path.unlink()
    total = VALID_SESSIONS + 1 + 4 * NEG_ATTEMPTS
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "server",
               "--pki-dir", str(pki_dir), "--port-file", str(port_file),
               "--log-path", str(events_file), "--max-connections", str(total)]
    stdout_handle = stdout_file.open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=str(ROOT), stdout=stdout_handle, stderr=subprocess.STDOUT)
    started = now_iso()
    results_ready = False
    try:
        port = None
        deadline = time.time() + 15
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError("server exited before publishing its port")
            if port_file.exists() and port_file.read_text(encoding="utf-8").strip():
                port = int(port_file.read_text(encoding="utf-8"))
                break
            time.sleep(0.05)
        if port is None:
            raise TimeoutError("server did not publish its port")
        valid_ctx = make_client_context(pki, "client")
        missing_ctx = make_client_context(pki, None)
        rogue_ctx = make_client_context(pki, "rogue")

        valid: list[dict] = []
        for i in range(VALID_SESSIONS):
            rec = one_valid_session(valid_ctx, port)
            rec["session"] = i
            valid.append(rec)
            print("valid", i + 1, rec.get("success"), rec.get("handshake_ms"), rec.get("roundtrip_ms"), flush=True)

        # One established session for bidirectional application-payload throughput.
        blob = random.Random(20261217).randbytes(ECHO_BYTES)
        echo = {"ok": False}
        tls = None
        try:
            tls, echo["handshake_ms"] = open_session(valid_ctx, port)
            if recv_frame(tls) != READY:
                raise RuntimeError("bad READY before echo")
            send_frame(tls, PING)
            if recv_frame(tls) != PONG:
                raise RuntimeError("bad PONG before echo")
            t0 = time.perf_counter_ns()
            send_frame(tls, blob)
            returned = recv_frame(tls)
            echo["roundtrip_seconds"] = (time.perf_counter_ns() - t0) / 1e9
            echo["payload_bytes_each_direction"] = ECHO_BYTES
            echo["echo_equal"] = returned == blob
            echo["ok"] = bool(returned == blob)
            echo["sha256_payload"] = hashlib.sha256(blob).hexdigest()
            echo["bidirectional_payload_mib_s"] = (2 * ECHO_BYTES / 1048576) / echo["roundtrip_seconds"]
            echo["one_way_payload_mib_s"] = (ECHO_BYTES / 1048576) / echo["roundtrip_seconds"]
            send_frame(tls, CLOSE)
        except Exception as exc:
            echo["error_type"] = type(exc).__name__
            echo["error_message"] = str(exc).replace("\n", " ")[:300]
        finally:
            if tls is not None:
                tls.close()

        negative: list[dict] = []
        for kind, ctx in (("missing_client_cert", missing_ctx), ("untrusted_client_ca", rogue_ctx)):
            for i in range(NEG_ATTEMPTS):
                rec = attempt_expect_reject(ctx, port)
                rec.update({"kind": kind, "attempt": i})
                negative.append(rec)
        for i in range(NEG_ATTEMPTS):
            rec = attempt_expect_reject(None, port)
            rec.update({"kind": "plaintext_tcp", "attempt": i})
            negative.append(rec)
        for i in range(NEG_ATTEMPTS):
            observation, proxy = tamper_attempt(port, valid_ctx)
            observation.update({"kind": "tampered_tls_application_data", "attempt": i})
            observation["rejected"] = bool(observation.get("rejected") and proxy.get("app_data_tampered"))
            negative.append(observation)
            print("tamper", i + 1, observation.get("rejected"), observation.get("client_error_type"), proxy, flush=True)

        try:
            return_code = process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.terminate()
            return_code = process.wait(timeout=10)
        stdout_handle.flush()
        events = []
        if events_file.exists():
            for line in events_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
        valid_ok = sum(r.get("success", False) for r in valid)
        negative_rejected = sum(r.get("rejected", False) for r in negative)
        by_kind = {}
        for r in negative:
            k = r["kind"]
            by_kind.setdefault(k, {"n": 0, "rejected": 0})
            by_kind[k]["n"] += 1
            by_kind[k]["rejected"] += int(r["rejected"])
        server_ok = sum(e.get("status") == "ok" for e in events)
        payload = {
            "status": "completed" if len(events) == total else "completed_with_event_count_mismatch",
            "started": started, "finished": now_iso(), "port": port,
            "server_return_code": return_code, "expected_server_events": total,
            "server_events": len(events), "server_status_ok": server_ok,
            "protocol": {"tls_version": "TLS 1.3 only", "role": "client and server both verify the peer",
                         "hostname": "127.0.0.1", "san": ["localhost", "127.0.0.1"],
                         "valid_sessions": VALID_SESSIONS, "negative_attempts_per_kind": NEG_ATTEMPTS,
                         "ready": READY.decode(), "ping": PING.decode(), "pong": PONG.decode(),
                         "echo_bytes_each_direction": ECHO_BYTES},
            "valid_sessions": valid,
            "valid_summary": {"n": len(valid), "passed": valid_ok, "all_passed": valid_ok == VALID_SESSIONS,
                              "handshake_ms": percentile_rows([r["handshake_ms"] for r in valid if r.get("success")]),
                              "roundtrip_ms": percentile_rows([r["roundtrip_ms"] for r in valid if r.get("success")]),
                              "protocols": sorted({r.get("protocol") for r in valid if r.get("protocol")}),
                              "ciphers": sorted({r.get("cipher") for r in valid if r.get("cipher")})},
            "echo": echo,
            "negative": negative, "negative_summary": {
                "n": len(negative), "rejected": negative_rejected, "all_rejected": negative_rejected == len(negative),
                "by_kind": by_kind,
            },
            "server_log_summary": {
                "handshake_ok": sum(bool(e.get("handshake_ok")) for e in events),
                "status_ok": server_ok,
                "status_counts": {s: sum(e.get("status") == s for e in events)
                                  for s in sorted({e.get("status") for e in events})},
                "authenticated_client_cert_sha256": pki["certificates"][2]["sha256_fingerprint"],
            },
            "environment": {"python": sys.version, "openssl": ssl.OPENSSL_VERSION,
                            "platform": sys.platform, "loopback_only": True},
            "judgement": {
                "valid_30_of_30": valid_ok == VALID_SESSIONS,
                "negative_20_of_20": negative_rejected == len(negative),
                "event_accounting_ok": len(events) == total and server_ok == VALID_SESSIONS + 1,
                "echo_ok": bool(echo.get("ok")),
            },
        }
        payload["judgement"]["functional_closure"] = all(payload["judgement"].values())
        write_json(out / "results.json", payload)
        results_ready = True
        with (out / "valid_sessions.csv").open("w", newline="", encoding="utf-8") as f:
            columns = ["session", "success", "handshake_ms", "roundtrip_ms", "protocol", "cipher",
                       "ready_ok", "pong_ok", "error_type"]
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader(); w.writerows(valid)
        with (out / "negative_attempts.csv").open("w", newline="", encoding="utf-8") as f:
            columns = ["kind", "attempt", "rejected", "tls_handshake_returned", "client_error_type",
                       "client_error_message", "tamper", "plaintext_reply_hex"]
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            for r in negative:
                row = dict(r)
                row["tamper"] = json.dumps(r.get("tamper", {}), ensure_ascii=False) if r.get("tamper") else ""
                w.writerow(row)
        print(json.dumps({k: payload[k] for k in ("status", "valid_summary", "echo",
                                                    "negative_summary", "judgement")},
                         ensure_ascii=False, indent=2), flush=True)
        return payload
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        stdout_handle.close()
        if not results_ready and stdout_file.exists():
            print("server stdout tail:", stdout_file.read_text(encoding="utf-8", errors="replace")[-1500:])


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("server")
    server.add_argument("--pki-dir", type=Path, required=True)
    server.add_argument("--port-file", type=Path, required=True)
    server.add_argument("--log-path", type=Path, required=True)
    server.add_argument("--max-connections", type=int, default=0)
    run = sub.add_parser("run")
    run.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "tcp_mtls")
    run.add_argument("--pki-dir", type=Path, default=ROOT / "outputs" / "tcp_mtls" / "pki")
    args = parser.parse_args()
    if args.mode == "server":
        server_main(args.pki_dir, args.port_file, args.log_path, args.max_connections)
    else:
        run_experiment(args.pki_dir, args.out_dir)


if __name__ == "__main__":
    main()
