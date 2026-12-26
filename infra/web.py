"""Serve the ArmType editor and save private word choices in the Modal Volume."""

from asyncio import Semaphore
from collections import defaultdict, deque
from contextlib import closing
import hashlib
import hmac
from html import escape
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
from string import Template
from threading import Lock
import time
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from armtype.dictation import FORMATS, MAX_BYTES, MAX_SECONDS

from armtype.transliteration.suggestions import WORD, build_suggestions, can_skip_model, normalize


# Keep the small account database separate from checkpoints and training material.
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token BLOB PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS choices (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    context TEXT NOT NULL, position INTEGER NOT NULL, original TEXT NOT NULL, previous TEXT NOT NULL,
    replacement TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('change','accept','term')),
    uses INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS choices_lookup ON choices(user_id, context, position, original, id);
"""
MAX_TEXT = 3500
SESSION_SECONDS = 7 * 24 * 60 * 60
COOKIE = "armtype_session"
DUMMY_HASH = bytes(48)
INVALID_UNICODE = re.compile(r"[\ud800-\udfff]")


# Hash each password with a unique salt and a memory-hard password function.
def password_hash(password, salt):
    return salt + hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1,
                                  maxmem=192 * 1024 * 1024, dklen=32)


# Bound incoming request bodies before sending any data to a model worker.
async def read_bytes(request, limit):
    chunks = bytearray()
    try:
        async for chunk in request.stream():
            if len(chunks) + len(chunk) > limit:
                raise HTTPException(413, "Մուտքագրված տվյալները չափազանց մեծ են։")
            chunks.extend(chunk)
    except ClientDisconnect:
        raise HTTPException(400, "Հարցումն ընդհատվել է։") from None
    return chunks


# Validate the JSON shape after applying the same byte limit.
async def read_object(request, limit=32768):
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Հարցման ձևաչափը չի աջակցվում։")
    try:
        value = json.loads((await read_bytes(request, limit)).decode("utf-8"))
    except (ValueError, RecursionError):
        raise HTTPException(400, "Անվավեր տվյալներ։") from None
    if not isinstance(value, dict):
        raise HTTPException(400, "Անվավեր տվյալներ։")
    return value


# Keep writes serialized in one Modal container. Publish a complete SQLite snapshot per mutation.
class Accounts:
    # Load the persisted database on cold start and initialize an empty store for first use.
    def __init__(self, path, commit):
        self.path = Path(path)
        self.commit = commit
        self.lock = Lock()
        self.snapshot = self.path.read_bytes() if self.path.exists() else None
        self.run(lambda db: db.executescript(SCHEMA))

    # Operate on a private in-memory SQLite copy, then commit complete changes to a single file.
    def run(self, operation, *, write=False):
        with self.lock, closing(sqlite3.connect(":memory:")) as db:
            if self.snapshot:
                db.deserialize(self.snapshot)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            result = operation(db)
            if write or self.snapshot is None:
                db.commit()
                updated = db.serialize()
                if write:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = self.path.with_suffix(".tmp")
                    temporary.write_bytes(updated)
                    previous = self.path.read_bytes() if self.path.exists() else None
                    os.replace(temporary, self.path)
                    try:
                        self.commit()
                    except Exception:
                        if previous is None:
                            self.path.unlink(missing_ok=True)
                        else:
                            temporary.write_bytes(previous)
                            os.replace(temporary, self.path)
                        raise
                self.snapshot = updated
            return result

    # Read the latest version of each choice only for the signed-in account.
    def choices(self, user_id):
        return self.run(lambda db: [dict(row) for row in db.execute(
            """SELECT * FROM choices WHERE user_id = ? AND id IN
            (SELECT max(id) FROM choices WHERE user_id = ? GROUP BY context, position, original)
            ORDER BY id DESC""", (user_id, user_id))])


# Build the site with injectable storage and converter so tests use isolated data.
def create_site(ui, path, commit, convert, *, dictionary=None, testing=False, dictate=None,
                notices=None, admin_user_id=None, admin_template=None):
    site = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    accounts = Accounts(path, commit)
    activity = defaultdict(deque)
    password_slots = Semaphore(2)

    # Allow guest use while bounding conversion and sign-in attempts per client.
    def limit(request, group, amount, seconds):
        now = time.monotonic()
        if len(activity) > 2048:
            activity.clear()
        address = request.client.host if request.client else ""
        forwarded = request.headers.get("x-forwarded-for", "")
        key = (group, forwarded.split(",")[-1].strip() or address)
        bucket = activity[key]
        while bucket and now - bucket[0] >= seconds:
            bucket.popleft()
        if len(bucket) >= amount:
            raise HTTPException(429, "Մի փոքր սպասիր և նորից փորձիր։")
        bucket.append(now)

    # Resolve identity from a hashed server-side session rather than client-provided IDs.
    def viewer(request, required=False):
        token = request.cookies.get(COOKIE, "")
        user = None
        if re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            user = accounts.run(lambda db: db.execute(
                "SELECT users.id, users.username FROM users JOIN sessions ON users.id=sessions.user_id "
                "WHERE sessions.token=? AND sessions.expires>?", (hashlib.sha256(token.encode()).digest(), int(time.time()))
            ).fetchone())
        if user is None and required:
            raise HTTPException(401, "Մուտք գործիր, որ պահպանես ուղղումդ։")
        return user

    # Reject browser mutations originating from another site and keep personal responses out of caches.
    @site.middleware("http")
    async def protect(request, call_next):
        origin = request.headers.get("origin")
        if origin and request.method not in {"GET", "HEAD", "OPTIONS"}:
            try:
                parsed_origin = urlsplit(origin)
                allowed = (parsed_origin.netloc == request.headers.get("host")
                           and parsed_origin.scheme == ("http" if testing else "https"))
            except ValueError:
                allowed = False
            if not allowed:
                return JSONResponse({"detail": "Անվավեր հարցում։"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        if request.url.path.startswith(("/api/", "/admin/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    # Serve only the three authored UI assets and the confirmed application routes.
    @site.get("/")
    @site.get("/editor")
    @site.get("/my-corrections")
    def screen():
        return FileResponse(Path(ui) / "index.html", media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-cache"})

    if notices is not None:
        @site.get("/licenses")
        def third_party_notices():
            return FileResponse(notices, media_type="text/plain; charset=utf-8")

    @site.get("/assets/{name}")
    def asset(name: str):
        if name not in {"app.css", "app.js"}:
            raise HTTPException(404)
        return FileResponse(Path(ui) / name, headers={"Cache-Control": "no-cache"})

    # Return identity without exposing the session token or password hash.
    @site.get("/api/me")
    def me(request: Request):
        user = viewer(request)
        return {"username": user["username"] if user else None}

    # Expose account and correction summaries only to the explicitly configured owner.
    if admin_user_id is not None and admin_template is not None:
        database_page = Template(Path(admin_template).read_text(encoding="utf-8"))

        # Require the current session to resolve to the owner's immutable account ID.
        @site.get("/admin/database", response_class=HTMLResponse)
        def database(request: Request, user_id: int | None = Query(None, ge=1, le=2**63 - 1),
                     after: int = Query(0, ge=0, le=2**63 - 1),
                     before_choice: int | None = Query(None, ge=1, le=2**63 - 1)):
            owner = viewer(request)
            if owner is None:
                return HTMLResponse(
                    '<!doctype html><html lang="hy"><meta charset="utf-8">'
                    '<title>Մուտք գործիր</title><p>Մուտք գործիր քո ադմին հաշվով։</p>'
                    '<p><a href="/editor">Բացել խմբագրիչը</a></p></html>',
                    status_code=401,
                )
            if owner["id"] != admin_user_id:
                raise HTTPException(403, "Այս էջը հասանելի է միայն ադմինին։")

            # Query only explicit display fields in an SQLite connection that cannot write.
            def read(db):
                db.execute("PRAGMA query_only = ON")
                totals = db.execute(
                    "SELECT (SELECT count(*) FROM users), "
                    "(SELECT count(*) FROM sessions WHERE expires > ?), "
                    "(SELECT count(*) FROM choices)", (int(time.time()),)
                ).fetchone()
                users = db.execute(
                    "SELECT users.id, users.username, "
                    "(SELECT count(*) FROM choices WHERE choices.user_id=users.id) AS choices "
                    "FROM users WHERE id > ? ORDER BY id LIMIT 51", (after,)
                ).fetchall()
                selected = db.execute("SELECT id, username FROM users WHERE id=?", (user_id,)).fetchone()
                if user_id is not None and selected is None:
                    raise HTTPException(404, "Հաշիվը չի գտնվել։")
                choices = db.execute(
                    "SELECT id, original, previous, replacement, context, kind, uses FROM choices "
                    "WHERE user_id=? AND (? IS NULL OR id<?) ORDER BY id DESC LIMIT 51",
                    (user_id, before_choice, before_choice),
                ).fetchall() if selected else []
                return totals, users, selected, choices

            # Escape stored text in the server-rendered page and keep results bounded.
            totals, users, selected, choices = accounts.run(read)
            account_rows = [
                f'<tr><td>{row["id"]}</td><td><a href="?user_id={row["id"]}&amp;after={after}">'
                f'{escape(row["username"])}</a></td><td>{row["choices"]}</td></tr>'
                for row in users[:50]
            ]
            choice_rows = [
                "<tr>" + "".join(f"<td>{escape(str(row[field]))}</td>"
                                 for field in ("original", "previous", "replacement", "context", "kind", "uses"))
                + "</tr>" for row in choices[:50]
            ]
            next_accounts = (
                f'<p><a href="?after={users[49]["id"]}">Հաջորդ 50 հաշիվները</a></p>'
                if len(users) == 51 else ""
            )
            next_choices = (
                f'<p><a href="?user_id={user_id}&amp;after={after}&amp;before_choice={choices[49]["id"]}">'
                "Հաջորդ 50 ուղղումները</a></p>" if len(choices) == 51 else ""
            )
            return HTMLResponse(database_page.substitute(
                username=escape(owner["username"]),
                users=totals[0], sessions=totals[1], choices=totals[2],
                account_rows="".join(account_rows) or '<tr><td colspan="3">Հաշիվներ չկան։</td></tr>',
                next_accounts=next_accounts,
                selected=escape(selected["username"]) if selected else "Ընտրիր հաշիվ աղյուսակից",
                choice_rows="".join(choice_rows) or '<tr><td colspan="6">Ցուցադրվող ուղղումներ չկան։</td></tr>',
                next_choices=next_choices,
            ))

    # Create or validate an account and rotate to a fresh session.
    @site.post("/api/session/{action}")
    async def session(action: str, request: Request):
        if action not in {"login", "register", "logout"}:
            raise HTTPException(404)
        if action == "logout":
            token = request.cookies.get(COOKIE, "")
            if viewer(request):
                accounts.run(lambda db: db.execute("DELETE FROM sessions WHERE token=?",
                             (hashlib.sha256(token.encode()).digest(),)), write=True)
            response = JSONResponse({"username": None})
            response.delete_cookie(COOKIE, secure=not testing, httponly=True, samesite="lax")
            return response
        limit(request, "account", 8, 60)
        payload = await read_object(request, 4096)
        username, password = payload.get("username"), payload.get("password")
        if (not isinstance(username, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username)
                or not isinstance(password, str) or not 10 <= len(password) <= 128 or INVALID_UNICODE.search(password)):
            raise HTTPException(400, "Օգտանունը գրիր լատինատառ։ Գաղտնաբառը պետք է լինի առնվազն 10 նիշ։")
        username = username.lower()
        token = secrets.token_urlsafe(32)
        expires = int(time.time()) + SESSION_SECONDS
        user = accounts.run(lambda db: db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone())
        salt = secrets.token_bytes(16) if action == "register" else (user["password"][:16] if user else DUMMY_HASH[:16])
        # Cap concurrent scrypt jobs (128 MiB per hash) in the shared web worker.
        async with password_slots:
            digest = await run_in_threadpool(password_hash, password, salt)

        # Make registration and session creation a single committed operation.
        def create(db):
            if action == "register":
                try:
                    user_id = db.execute("INSERT INTO users(username,password) VALUES(?,?)", (username, digest)).lastrowid
                except sqlite3.IntegrityError as exc:
                    raise HTTPException(409, "Այս օգտանունն արդեն զբաղված է։") from exc
            else:
                if not user or not hmac.compare_digest(digest, user["password"] if user else DUMMY_HASH):
                    raise HTTPException(401, "Օգտանունը կամ գաղտնաբառը սխալ է։")
                user_id = user["id"]
            db.execute("DELETE FROM sessions WHERE expires<=?", (int(time.time()),))
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).digest(), user_id, expires))

        await run_in_threadpool(accounts.run, create, write=True)
        response = JSONResponse({"username": username})
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, secure=not testing, samesite="lax")
        return response

    # Accept a short guest recording without writing audio or transcripts to the account database.
    @site.post("/api/dictate")
    async def dictate_audio(request: Request):
        if dictate is None:
            raise HTTPException(503, "Թելադրանքն այս պահին հասանելի չէ։")
        limit(request, "dictate", 6, 60)
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type not in FORMATS:
            raise HTTPException(415, "Այս ձայնագրության ձևաչափը չի աջակցվում։")
        audio = await read_bytes(request, MAX_BYTES)
        if not audio:
            raise HTTPException(400, "Ձայնագրությունը դատարկ է։")

        # Run recognition outside the event loop and map expected audio problems to client errors.
        try:
            result = await run_in_threadpool(dictate, bytes(audio), media_type)
            if not isinstance(result.get("text"), str) and result.get("error") not in {"invalid_audio", "too_long"}:
                raise ValueError("Invalid speech worker response")
        except Exception:
            raise HTTPException(503, "Թելադրանքն այս պահին հասանելի չէ։ Փորձիր նորից։") from None
        if result.get("error") == "too_long":
            raise HTTPException(413, f"Թելադրիր առավելագույնը {MAX_SECONDS} վայրկյան։")
        if result.get("error") == "invalid_audio":
            raise HTTPException(400, "Ձայնագրությունը չհաջողվեց կարդալ։")
        return {"text": result["text"]}

    # Return one guest conversion or apply only the current account's saved choices.
    @site.post("/api/convert")
    async def convert_text(request: Request, response: Response):
        started = time.perf_counter()
        limit(request, "convert", 20, 60)
        payload = await read_object(request)
        source = payload.get("text")
        if not isinstance(source, str) or not source.strip() or len(source) > MAX_TEXT or INVALID_UNICODE.search(source):
            raise HTTPException(400, f"Գրիր վավեր տեքստ՝ մինչև {MAX_TEXT} նիշ։")
        remember = payload.get("remember", True)
        if not isinstance(remember, bool):
            raise HTTPException(400, "Անվավեր տվյալներ։")
        user = viewer(request)
        memory = accounts.choices(user["id"]) if user and remember else []
        # Preserve literal input on the CPU when no token requires model inference.
        model_started = time.perf_counter()
        try:
            if can_skip_model(source):
                result = {"text": source, "checkpoint": None, "finish_reason": "lexicon", "truncated": False,
                          "generated_tokens": 0, "max_new_tokens": 896, "inference_ms": 0.0, "setup_ms": 0.0}
            else:
                result = await run_in_threadpool(convert, source)
            model_finished = time.perf_counter()
            text = result["text"]
            if not isinstance(text, str) or not isinstance(result["truncated"], bool):
                raise ValueError("Invalid conversion worker response")
            enriched = (await run_in_threadpool(build_suggestions, source, text, memory, dictionary)
                        if not result["truncated"] else {"text": text, "words": [], "applied": [], "auto_count": 0})
        except Exception:
            raise HTTPException(503, "Փոխարկումն այս պահին հասանելի չէ։ Փորձիր նորից։") from None
        spelling_finished = time.perf_counter()
        if enriched["applied"] and user:
            def count(db):
                db.executemany("UPDATE choices SET uses=uses+1 WHERE user_id=? AND id=?",
                               [(user["id"], entry) for entry in enriched["applied"]])
            await run_in_threadpool(accounts.run, count, write=True)
        # Expose the existing API timings in DevTools to compare server work with network time.
        timing = {
            "model_request": round((model_finished - model_started) * 1000, 1),
            "spelling": round((spelling_finished - model_finished) * 1000, 1),
            "service": round((time.perf_counter() - started) * 1000, 1),
        }
        response.headers["Server-Timing"] = ", ".join(
            f"{name};dur={duration:.1f}"
            for name, duration in (
                *timing.items(), ("model_setup", result.get("setup_ms")),
                ("inference", result.get("inference_ms")),
            )
            if duration is not None
        )
        return {**result, **enriched, "timing_ms": timing}

    # List personal memory without returning private account or session fields.
    @site.get("/api/choices")
    def list_choices(request: Request):
        user = viewer(request, True)
        return {"choices": accounts.choices(user["id"])}

    # Persist a typed replacement, explicit acceptance, or exact literal protection.
    @site.post("/api/choices")
    async def save_choice(request: Request):
        user = viewer(request, True)
        payload = await read_object(request, 8192)
        kind = payload.get("kind")
        original, previous, replacement = [payload.get(key) for key in ("original", "previous", "replacement")]
        context, position = payload.get("context"), payload.get("position")
        if (not isinstance(kind, str) or kind not in {"change", "accept", "term"} or
                not all(isinstance(value, str) and 0 < len(value) <= 160 and WORD.search(value)
                        and not INVALID_UNICODE.search(value) and "\n" not in value and "\r" not in value
                        for value in (original, previous, replacement))):
            raise HTTPException(400, "Ուղղման համար գրիր վավեր բառ կամ տերմին։")
        if kind == "term":
            context, position = "", -1
        else:
            words = WORD.findall(context) if isinstance(context, str) and len(context) <= MAX_TEXT else ()
            if (type(position) is not int or not 0 <= position < len(words)
                    or INVALID_UNICODE.search(context) or words[position] != original):
                raise HTTPException(400, "Այս բառի սկզբնական համատեքստը չի գտնվել։")
            context = normalize(context)
        if kind == "accept":
            replacement = previous
        limit(request, "write", 40, 60)

        # Keep short version history so the last save can be undone independently of text editing.
        def insert(db):
            return db.execute("INSERT INTO choices(user_id,context,position,original,previous,replacement,kind) "
                              "VALUES(?,?,?,?,?,?,?)",
                              (user["id"], context, position, original, previous, replacement, kind)).lastrowid
        return {"id": accounts.run(insert, write=True)}

    # Delete only the acting account's selected entry or its full history when forgotten.
    @site.delete("/api/choices/{entry_id}")
    def remove_choice(entry_id: int, request: Request, forget: bool = False):
        user = viewer(request, True)

        # The all-versions operation prevents a forgotten choice from resurfacing.
        def remove(db):
            choice = db.execute("SELECT context,position,original FROM choices WHERE user_id=? AND id=?",
                                (user["id"], entry_id)).fetchone()
            if not choice:
                raise HTTPException(404, "Ուղղումը չի գտնվել։")
            if forget:
                db.execute("DELETE FROM choices WHERE user_id=? AND context=? AND position=? AND original=?",
                           (user["id"], choice["context"], choice["position"], choice["original"]))
            else:
                db.execute("DELETE FROM choices WHERE user_id=? AND id=?", (user["id"], entry_id))
        accounts.run(remove, write=True)
        return {"ok": True}

    return site
