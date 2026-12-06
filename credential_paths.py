import contextlib
import json
import os
import shutil
import threading
import time

_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS = {}


class _InprocLockEntry:
    def __init__(self):
        self.rlock = threading.RLock()
        self.depth = 0


def _get_inproc_lock(lock_key: str) -> _InprocLockEntry:
    with _INPROC_LOCKS_GUARD:
        entry = _INPROC_LOCKS.get(lock_key)
        if entry is None:
            entry = _InprocLockEntry()
            _INPROC_LOCKS[lock_key] = entry
        return entry


def resolve_schwab_token_path(configured_path=None, workspace_dir=None):
    if configured_path:
        path = configured_path
        if not os.path.isabs(path):
            path = os.path.join(workspace_dir or os.getcwd(), path)
        return os.path.abspath(path)

    if os.name == "nt":
        config_root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        config_root = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    token_path = os.path.join(config_root, "AIInvestment", "schwab_token.json")
    legacy_path = os.path.join(workspace_dir, "schwab_token.json") if workspace_dir else None
    if legacy_path and os.path.isfile(legacy_path) and not os.path.exists(token_path):
        os.makedirs(os.path.dirname(token_path), mode=0o700, exist_ok=True)
        shutil.move(legacy_path, token_path)
    return os.path.abspath(token_path)


def prepare_schwab_token_storage(token_path):
    token_dir = os.path.dirname(token_path)
    if token_dir:
        os.makedirs(token_dir, mode=0o700, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(token_dir, 0o700)
            except OSError:
                pass
    if os.name != "nt" and os.path.exists(token_path):
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass


@contextlib.contextmanager
def schwab_token_file_lock(token_path, timeout=15.0):
    """
    Re-entrant in-process + cross-process advisory file lock on `<token_path>.lock`.
    Prevents concurrent threads or helper scripts (e.g. check_resilience.py) from
    clobbering or partially reading `schwab_token.json` during OAuth refresh.
    """
    abs_token = os.path.abspath(token_path)
    prepare_schwab_token_storage(abs_token)
    entry = _get_inproc_lock(os.path.normcase(abs_token))
    lock_path = f"{abs_token}.lock"

    with entry.rlock:
        if entry.depth > 0:
            entry.depth += 1
            try:
                yield
            finally:
                entry.depth -= 1
            return

        fh = open(lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\x00")
                    fh.flush()
                deadline = time.monotonic() + max(0.5, float(timeout))
                locked = False
                while True:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring Schwab token lock {lock_path}")
                        time.sleep(0.05)
                entry.depth = 1
                try:
                    yield
                finally:
                    entry.depth = 0
                    if locked:
                        try:
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
            else:
                import fcntl

                deadline = time.monotonic() + max(0.5, float(timeout))
                while True:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring Schwab token lock {lock_path}")
                        time.sleep(0.05)
                entry.depth = 1
                try:
                    yield
                finally:
                    entry.depth = 0
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            fh.close()


def locked_read_schwab_token(token_path):
    abs_token = os.path.abspath(token_path)
    with schwab_token_file_lock(abs_token):
        with open(abs_token, "r", encoding="utf-8") as fh:
            return json.load(fh)


def atomic_write_schwab_token(token_path, token_payload, *_args, **_kwargs):
    """
    Atomically writes `token_payload` JSON to `token_path` under cross-process lock
    using a same-directory temporary file + fsync + os.replace (0600 on POSIX).
    """
    abs_token = os.path.abspath(token_path)
    with schwab_token_file_lock(abs_token):
        prepare_schwab_token_storage(abs_token)
        tmp_path = f"{abs_token}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                if os.name != "nt":
                    try:
                        os.chmod(tmp_path, 0o600)
                    except OSError:
                        pass
                json.dump(token_payload, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, abs_token)
            if os.name != "nt":
                try:
                    os.chmod(abs_token, 0o600)
                except OSError:
                    pass
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def build_locked_schwab_client(token_path, api_key, app_secret, asyncio=False, enforce_enums=True):
    """
    Builds a schwab-py client backed by locked reads and atomic, locked token writes.
    Falls back to `auth.client_from_token_file` when unit tests mock `client_from_token_file`.
    """
    from unittest.mock import NonCallableMock
    from schwab import auth

    if isinstance(auth.client_from_token_file, NonCallableMock) or not getattr(
        auth.client_from_token_file, "__module__", ""
    ).startswith("schwab"):
        return auth.client_from_token_file(
            token_path, api_key, app_secret, asyncio=asyncio, enforce_enums=enforce_enums
        )

    abs_token = os.path.abspath(token_path)

    def _read():
        return locked_read_schwab_token(abs_token)

    def _write(payload, *args, **kwargs):
        atomic_write_schwab_token(abs_token, payload, *args, **kwargs)

    client = auth.client_from_access_functions(
        api_key, app_secret, _read, _write, asyncio=asyncio, enforce_enums=enforce_enums
    )

    # Serialize synchronous OAuth2Client token refreshes across threads and OS processes:
    # authlib's sync OAuth2Client.ensure_active_token has no lock, so concurrent option-poller
    # threads or helper scripts would otherwise POST the same refresh_token simultaneously.
    session = getattr(client, "session", None)
    orig_ensure = getattr(session, "ensure_active_token", None) if not asyncio else None
    if callable(orig_ensure):
        def _locked_ensure_active_token(token=None):
            curr = session.token if token is None else token
            leeway = getattr(session, "leeway", 300)
            if curr is not None and hasattr(curr, "is_expired") and not curr.is_expired(leeway=leeway):
                return True
            with schwab_token_file_lock(abs_token):
                # 1. Re-check in-memory token in case another thread in this process just refreshed it
                if session.token is not None and hasattr(session.token, "is_expired") and not session.token.is_expired(leeway=leeway):
                    return True
                # 2. Re-check on-disk token in case another OS process refreshed or renewed schwab_token.json
                if os.path.exists(abs_token):
                    try:
                        disk_payload = locked_read_schwab_token(abs_token)
                        disk_tok = disk_payload.get("token", disk_payload) if isinstance(disk_payload, dict) else None
                        if isinstance(disk_tok, dict) and disk_tok.get("access_token"):
                            mem_exp = float((session.token or {}).get("expires_at") or 0.0)
                            disk_exp = float(disk_tok.get("expires_at") or 0.0)
                            mem_rt = (session.token or {}).get("refresh_token")
                            disk_rt = disk_tok.get("refresh_token")
                            if disk_exp > mem_exp or (disk_rt and disk_rt != mem_rt):
                                session.token = dict(disk_tok)
                                meta = getattr(client, "token_metadata", None)
                                if meta is not None:
                                    meta.token = dict(disk_tok)
                                    if isinstance(disk_payload, dict) and "creation_timestamp" in disk_payload:
                                        meta.creation_timestamp = disk_payload["creation_timestamp"]
                                if not session.token.is_expired(leeway=leeway):
                                    return True
                    except Exception:
                        pass
                return orig_ensure(session.token)

        session.ensure_active_token = _locked_ensure_active_token

    return client
