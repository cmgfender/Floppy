"""Vestigo importer: game status, time played, ratings and dates.

Read-only: nothing is written back to Vestigo, and a read-only Vestigo API
token is enough. The API shapes below follow Vestigo 1.0.

Each run lists the library and asks for a game's detail (its IGDB id and
dates) only when the list shows the game changed, so a run with nothing new
costs one request per thousand games. Each link remembers what Vestigo last
reported and a game is written only when that changes, so a sync does not
undo an edit or deletion made in Floppy.
"""

import json
import logging
import re
from datetime import UTC, datetime
from decimal import Decimal

import app
from app.models import MediaTypes, Sources, Status
from app.providers import services
from app.services.synced_status import keep_held_status
from integrations import import_progress
from integrations.imports.helpers import (
    MediaImportError,
    retry_on_lock,
    save_tracked_entry,
)
from integrations.imports.reading_server import (
    ReadingServerImporter,
    parse_datetime,
    request_json,
)
from integrations.models import VestigoAccount, VestigoGameLink

logger = logging.getLogger(__name__)

ENTRY_SOURCE = "vestigo"
PAGE_SIZE = 1000
# Vestigo status -> Floppy status. "unset" follows play instead (_status).
STATUSES = {
    "playing": Status.IN_PROGRESS.value,
    "paused": Status.PAUSED.value,
    "beaten": Status.COMPLETED.value,
    "completed": Status.COMPLETED.value,
    "dropped": Status.DROPPED.value,
    "backlog": Status.PLANNING.value,
    "wishlist": Status.PLANNING.value,
}
# Vestigo keeps a date known only to its year or month ("2004", "2004-06");
# Floppy stores a day, so only whole days are imported.
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class VestigoClient:
    """Thin client for the Vestigo REST API."""

    def __init__(self, base_url: str, api_key: str):
        """Store the server URL and API token."""
        self.base_url = base_url.rstrip("/").removesuffix("/api/v1")
        self.api_key = api_key

    def _get(self, path: str, **params):
        return request_json(
            "Vestigo",
            "get",
            f"{self.base_url}/api/v1{path}",
            headers={"Authorization": f"Bearer {self.api_key}"},
            params=params or None,
        )

    def healthcheck(self):
        """Verify the address is a Vestigo server and the token is accepted."""
        health = self._get("/health")
        if not isinstance(health, dict) or health.get("app") != "vestigo":
            msg = "That address does not answer as a Vestigo server"
            raise MediaImportError(msg)
        return self._get("/games", limit=1)

    def games(self):
        """Yield ``(game, total)`` for every game Vestigo lists.

        Hidden games are left out, as Vestigo leaves them out of its own lists.
        """
        offset = 0
        seen = set()
        while True:
            payload = self._get(
                "/games",
                limit=PAGE_SIZE,
                offset=offset,
                sort="added",
            )
            games = payload.get("items") or []
            total = payload.get("total") or 0
            for game in games:
                # A game added while paging moves the rest down one place.
                if game["id"] not in seen:
                    seen.add(game["id"])
                    yield game, total
            offset += PAGE_SIZE
            if not games or offset >= total:
                return

    def game(self, game_id):
        """Return one game's detail."""
        return self._get(f"/games/{int(game_id)}")


def importer(identifier, user, mode):
    """Import Vestigo game data for a user."""
    return VestigoImporter(user).import_data()


def _status(game):
    """Return the Floppy status for a listed game, or None to leave it out.

    A game with no status in Vestigo is In progress while it was played in the
    last two weeks and Paused after that, as Floppy's Steam import decides.
    """
    status = STATUSES.get(game.get("status"))
    if status or not game.get("minutes"):
        return status
    return Status.IN_PROGRESS.value if game.get("recent_minutes") else Status.PAUSED.value


def _remote_state(game):
    """Return what Vestigo's list says about a game, to spot changes between runs."""
    return json.dumps(
        [
            game.get("status"),
            game.get("minutes"),
            game.get("rating"),
            game.get("notes"),
            game.get("last_played_at"),
            game.get("updated_at"),
            # Decides an unset game's status, and changes as play goes stale.
            bool(game.get("recent_minutes")),
        ],
        separators=(",", ":"),
    )


def _minutes(detail):
    """Return the time played, leaving out what Vestigo only estimates.

    Vestigo's optional "assumed hours" guess a time for consoles that report
    none, and copies the user stopped counting are excluded from its totals.
    """
    return sum(
        entry.get("playtime_min") or 0
        for entry in detail.get("entries") or []
        if not entry.get("excluded") and entry.get("kind") != "assumed"
    )


def _day(dates, kind):
    """Return the day Vestigo has for ``kind``: the one set, else its clue."""
    value = (dates or {}).get(kind) or {}
    day = value.get("on") or (value.get("clue") or {}).get("on")
    return parse_datetime(day) if day and DAY_RE.match(str(day)) else None


def _time(millis):
    """Return an aware datetime from Vestigo's milliseconds, or None."""
    if not millis:
        return None
    return datetime.fromtimestamp(millis / 1000, tz=UTC)


class VestigoImporter(ReadingServerImporter):
    """Import games from Vestigo."""

    service = "Vestigo"
    account_attr = "vestigo_account"
    account_model = VestigoAccount
    link_model = VestigoGameLink
    link_field = "vestigo_game_id"
    client_class = VestigoClient

    def _build_library_index(self):
        """Games match by IGDB id, not the book index the readers share."""
        return []

    def sync(self, cutoff, counts, links):
        """Import every game whose Vestigo data changed since the last run."""
        server = self.client.base_url.lower()
        for index, (game, total) in enumerate(self.client.games(), 1):
            import_progress.report(index, total, "Vestigo")
            status = _status(game)
            if status is None:
                # No status and never played: nothing to track yet.
                continue
            # Vestigo ids are small numbers, so keep servers apart.
            key = f"{server}::{game['id']}"
            state = _remote_state(game)
            link = links.get(key)
            if link and link.remote_state == state:
                counts["skipped"] += 1
                continue
            self._import_game(game, status, key, state, links, counts)

    def _import_game(self, game, status, key, state, links, counts):
        """Write one game, then remember what was written."""
        detail = self.client.game(game["id"])
        title = game.get("title") or f"Vestigo game {game['id']}"
        written = []
        link = links.get(key)
        previous = json.loads(link.remote_state) if link and link.remote_state else None

        def write(item):
            result = self._write_game(item, game, detail, status, previous)
            written.append(item)
            return result

        self.import_entry(
            links,
            key,
            title,
            counts,
            MediaTypes.GAME,
            lambda: self._resolve_game(game, detail, title),
            write,
        )
        if not written:
            return
        link = links[key]
        link.remote_state = state
        retry_on_lock(lambda: link.save(update_fields=["remote_state"]))

    def _resolve_game(self, game, detail, title):
        """Return the Floppy item a Vestigo game maps to, or None."""
        igdb_id = (detail.get("meta") or {}).get("igdb_id")
        cover = game.get("cover_url") or ""
        image = cover if cover.startswith(("https://", "http://")) else ""
        if not igdb_id and self.enable_provider_enrichment:
            try:
                results = services.search(
                    MediaTypes.GAME.value,
                    title,
                    1,
                    source=Sources.IGDB.value,
                ).get("results", [])
            except services.ProviderAPIError:
                # An outage is not "no such game": try again on the next run.
                return None
            if results:
                igdb_id = results[0]["media_id"]
                title = results[0].get("title") or title
                image = results[0].get("image") or image
        if not igdb_id:
            return (
                self.manual_item(MediaTypes.GAME, title)
                if self.account.create_missing
                else None
            )
        return app.models.Item.objects.get_or_create(
            media_id=str(igdb_id),
            source=Sources.IGDB.value,
            media_type=MediaTypes.GAME.value,
            defaults={"title": title, "image": image},
        )[0]

    def _write_game(self, item, game, detail, status, previous=None):
        """Save one game; return True if created, False if updated.

        ``previous`` is what Vestigo said at the last run (``_remote_state``),
        or None. A status set in Vestigo since then applies even over one set
        in Floppy; otherwise a Paused, Dropped or Completed status set in
        Floppy stands until Vestigo shows later play. A rating or notes
        changed in Floppy stand; ones still as Vestigo last sent follow
        Vestigo. Returns None when nothing changed.
        """
        model = app.models.Game
        existing = model.objects.filter(user=self.user, item=item).first()
        if (
            existing
            and game.get("status") not in STATUSES
            and existing.status in {Status.COMPLETED.value, Status.DROPPED.value}
        ):
            # Vestigo has no status for it, so time played after a game was
            # finished or dropped in Floppy does not reopen it.
            status = existing.status
        dates = detail.get("dates")
        completed = status == Status.COMPLETED.value
        planning = status == Status.PLANNING.value
        finished_on = (
            _day(dates, "completed")
            if game.get("status") == "completed"
            else _day(dates, "beaten")
        )
        defaults = {
            "progress": _minutes(detail),
            "status": status,
            "start_date": (existing.start_date if existing else None)
            or (None if planning else _day(dates, "started")),
            "end_date": (
                (existing.end_date if existing else None) or finished_on
                if completed
                else None
            ),
        }
        last_status, _, last_rating, last_notes = (previous or [None] * 4)[:4]
        chosen = previous is not None and game.get("status") != last_status
        if not (chosen and game.get("status") in STATUSES):
            defaults = keep_held_status(
                existing,
                defaults,
                _time(game.get("last_played_at")),
            )
        rating = game.get("rating")
        sent = None if last_rating is None else Decimal(str(round(last_rating, 1)))
        if rating is not None and (
            existing is None or existing.score in {None, sent}
        ):
            defaults["score"] = round(float(rating), 1)
        notes = (game.get("notes") or "").strip()
        if notes and (
            existing is None
            or not existing.notes
            or existing.notes == (last_notes or "").strip()
        ):
            defaults["notes"] = notes

        if existing and all(
            getattr(existing, field) == value for field, value in defaults.items()
        ):
            return None
        import_run_id = import_progress.get_current_import_run_id()
        if import_run_id:
            defaults["import_run_id"] = import_run_id
        save_tracked_entry(
            model,
            self.user,
            item,
            existing,
            defaults,
            {**defaults, "entry_source": ENTRY_SOURCE},
        )
        return existing is None
