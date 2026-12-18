"""SQLite persistence layer for API caching, daily prediction snapshots, and multi-venue trade ledger."""

from __future__ import annotations

import json
import math
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.config import get_settings
from src.engine.dk_math import american_to_implied_prob
from src.engine.sportsbook_math import american_to_decimal


TRADES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    sport TEXT NOT NULL,
    event_name TEXT NOT NULL,
    market_type TEXT NOT NULL,
    selection_label TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    fee_per_contract REAL NOT NULL,
    contracts INTEGER NOT NULL,
    total_cost REAL NOT NULL,
    model_prob REAL NOT NULL,
    fair_exit_price REAL NOT NULL,
    closing_price REAL,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN', 'WON', 'LOST', 'SOLD', 'PUSH', 'VOID', 'CASHOUT')),
    exit_or_settle_price REAL,
    exit_fee_per_contract REAL NOT NULL DEFAULT 0.0,
    pnl REAL NOT NULL DEFAULT 0.0,
    notes TEXT DEFAULT '',
    venue TEXT NOT NULL DEFAULT 'DKEX',
    bet_format TEXT NOT NULL DEFAULT 'CONTRACT',
    odds_american INTEGER,
    stake REAL,
    potential_payout REAL,
    is_bonus_bet INTEGER NOT NULL DEFAULT 0,
    strategy_tag TEXT NOT NULL DEFAULT 'EV',
    group_id TEXT,
    closing_odds_american INTEGER,
    closing_sharp_prob REAL,
    closing_captured_at REAL,
    entry_anchor_prob REAL,
    event_id TEXT
);
"""


SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    expires_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions_snapshot (
    pick_id TEXT PRIMARY KEY,
    slate_date TEXT NOT NULL,
    sport TEXT NOT NULL,
    event_id TEXT NOT NULL,
    event_name TEXT NOT NULL,
    start_time TEXT NOT NULL,
    market_type TEXT NOT NULL,
    selection_label TEXT NOT NULL,
    player_name TEXT,
    line_value REAL,
    recommended_side TEXT NOT NULL,
    contract_price REAL NOT NULL,
    fee_per_contract REAL NOT NULL,
    model_prob REAL NOT NULL,
    market_prob REAL,
    conservative_prob REAL NOT NULL,
    net_edge REAL NOT NULL,
    ev_per_contract REAL NOT NULL,
    roi_pct REAL NOT NULL,
    fair_entry_max_price REAL NOT NULL,
    fair_midgame_exit_price REAL NOT NULL,
    recommended_contracts INTEGER NOT NULL,
    recommended_outlay REAL NOT NULL,
    confidence_score INTEGER NOT NULL,
    confidence_tier TEXT NOT NULL,
    drivers_json TEXT NOT NULL,
    injury_notes TEXT,
    created_at REAL NOT NULL,
    closing_sharp_prob REAL,
    closing_captured_at REAL,
    clv_prob_shift REAL,
    clv_price_ratio REAL
);

{TRADES_TABLE_SQL}

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS line_overrides (
    override_key TEXT PRIMARY KEY,
    line_value REAL NOT NULL,
    contract_price REAL,
    side TEXT,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS odds_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at REAL NOT NULL,
    sport TEXT NOT NULL,
    odds_event_id TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    market_type TEXT NOT NULL,
    book_key TEXT NOT NULL,
    is_sharp INTEGER NOT NULL DEFAULT 0,
    line_value REAL,
    price_a INTEGER NOT NULL,
    price_b INTEGER NOT NULL,
    devig_prob_a REAL NOT NULL,
    devig_method_spread REAL NOT NULL DEFAULT 0.0,
    overround REAL NOT NULL DEFAULT 0.0
);
"""

# Secondary indexes on frequently filtered/sorted columns. Created after the trades
# migration (a legacy `trades` table may not yet have the `venue` column, and the
# rebuild drops any indexes on the old table).
INDEX_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_predictions_slate "
    "ON predictions_snapshot (slate_date, confidence_score DESC, net_edge DESC)",
    "CREATE INDEX IF NOT EXISTS idx_predictions_event ON predictions_snapshot (sport, event_id)",
    "CREATE INDEX IF NOT EXISTS idx_api_cache_expires ON api_cache (expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_trades_venue ON trades (venue, id)",
    "CREATE INDEX IF NOT EXISTS idx_trades_group ON trades (group_id)",
    "CREATE INDEX IF NOT EXISTS idx_line_overrides_updated ON line_overrides (updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_odds_history_lookup "
    "ON odds_history (sport, home_team, away_team, market_type, recorded_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_odds_history_event "
    "ON odds_history (sport, odds_event_id, recorded_at DESC)",
)

# Expired cache rows are kept around this long so `allow_stale=True` fallbacks keep
# working during API outages, then pruned so the table does not grow without bound.
STALE_CACHE_RETENTION_SECONDS = 7 * 86400

# Schema creation / migration only needs to run once per DB file per process. The web
# app instantiates `Database(...)` per request, so re-running DDL every time is wasteful.
_INITIALIZED_DB_PATHS: set[str] = set()
_INIT_LOCK = threading.Lock()


class Database:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(get_settings().db_path)
        key = str(self.db_path.absolute())
        if key in _INITIALIZED_DB_PATHS and self.db_path.exists():
            return
        with _INIT_LOCK:
            if key in _INITIALIZED_DB_PATHS and self.db_path.exists():
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
            _INITIALIZED_DB_PATHS.add(key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        # Wait for concurrent FastAPI worker threads instead of failing with "database is locked"
        conn.execute("PRAGMA busy_timeout = 15000")
        # Safe with WAL and markedly cheaper commits than the FULL default
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """
        Yield a connection that commits on success, rolls back on error, and is ALWAYS closed.
        (`with sqlite3.connect(...) as conn` only manages the transaction; it never closes.)
        """
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._session() as conn:
            try:
                # Persistent per-file setting: readers no longer block on writers
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.DatabaseError:
                pass  # e.g. filesystems without shared-memory support; keep default journal
            conn.executescript(SCHEMA_SQL)
            # Explicit write transaction so the legacy table rebuild (DROP + RENAME) is atomic
            # and concurrent processes cannot both attempt the migration.
            conn.execute("BEGIN IMMEDIATE")
            self._migrate_trades_table(conn)
            self._migrate_predictions_table(conn)
            for stmt in INDEX_SQL:
                try:
                    conn.execute(stmt)
                except sqlite3.OperationalError:
                    pass  # unexpected legacy column layout; indexes are only an optimization
            conn.execute(
                "DELETE FROM api_cache WHERE expires_at < ?",
                (time.time() - STALE_CACHE_RETENTION_SECONDS,),
            )

    @staticmethod
    def _migrate_trades_table(conn: sqlite3.Connection) -> None:
        """
        Idempotent migration upgrading legacy DKeX-only `trades` tables (with strict
        CHECK constraints) to the unified multi-venue (DKeX / DraftKings / FanDuel) schema
        and adding normalized CLV columns while preserving 100% of existing rows and IDs.
        """
        cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(trades)").fetchall()
        }
        row_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='trades'"
        ).fetchone()
        table_sql = str(row_sql["sql"] if row_sql else "")

        needs_rebuild = (
            "venue" not in cols
            or "closing_odds_american" not in cols
            or "'PUSH'" not in table_sql
            or "CHECK(side IN" in table_sql
        )
        if needs_rebuild:
            conn.execute("DROP TABLE IF EXISTS trades_migrated")
            conn.execute(
                TRADES_TABLE_SQL.replace(
                    "CREATE TABLE IF NOT EXISTS trades", "CREATE TABLE trades_migrated"
                )
            )

            # Copy all columns that exist in the legacy table; newly added columns receive defaults
            target_cols = [
                "id",
                "created_at",
                "sport",
                "event_name",
                "market_type",
                "selection_label",
                "side",
                "entry_price",
                "fee_per_contract",
                "contracts",
                "total_cost",
                "model_prob",
                "fair_exit_price",
                "closing_price",
                "status",
                "exit_or_settle_price",
                "exit_fee_per_contract",
                "pnl",
                "notes",
                "venue",
                "bet_format",
                "odds_american",
                "stake",
                "potential_payout",
                "is_bonus_bet",
                "strategy_tag",
                "group_id",
                "closing_odds_american",
                "closing_sharp_prob",
                "closing_captured_at",
                "entry_anchor_prob",
                "event_id",
            ]
            shared = [c for c in target_cols if c in cols]
            col_list = ", ".join(shared)
            conn.execute(
                f"INSERT INTO trades_migrated ({col_list}) SELECT {col_list} FROM trades"
            )
            conn.execute("DROP TABLE trades")
            conn.execute("ALTER TABLE trades_migrated RENAME TO trades")
            return

        # Additive CLV columns on already-migrated multi-venue tables (no rebuild needed)
        extra_cols = (
            ("closing_sharp_prob", "REAL"),
            ("closing_captured_at", "REAL"),
            ("entry_anchor_prob", "REAL"),
            ("event_id", "TEXT"),
        )
        for col_name, col_type in extra_cols:
            if col_name not in cols:
                conn.execute(f"ALTER TABLE trades ADD COLUMN {col_name} {col_type}")

    @staticmethod
    def _migrate_predictions_table(conn: sqlite3.Connection) -> None:
        """Idempotently add automated CLV tracking columns to predictions_snapshot."""
        cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(predictions_snapshot)").fetchall()
        }
        for col_name, col_type in (
            ("closing_sharp_prob", "REAL"),
            ("closing_captured_at", "REAL"),
            ("clv_prob_shift", "REAL"),
            ("clv_price_ratio", "REAL"),
        ):
            if col_name not in cols:
                conn.execute(
                    f"ALTER TABLE predictions_snapshot ADD COLUMN {col_name} {col_type}"
                )

    # --- Persistent UI settings helpers ---
    def get_app_settings(self) -> dict[str, str]:
        with self._session() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def set_app_settings(self, updates: dict[str, str]) -> None:
        if not updates:
            return
        now = time.time()
        with self._session() as conn:
            conn.executemany(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                [(str(k), str(v), now) for k, v in updates.items()],
            )

    # --- Cache helpers ---
    def get_cache(self, key: str) -> Any | None:
        payload, _ = self.get_cache_with_age(key)
        return payload

    def get_cache_with_age(self, key: str, allow_stale: bool = False) -> tuple[Any | None, float | None]:
        now = time.time()
        with self._session() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at, updated_at FROM api_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None, None
        age = max(0.0, now - float(row["updated_at"]))
        if not allow_stale and float(row["expires_at"]) < now:
            return None, None
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, ValueError):
            return None, None  # corrupt cache row behaves like a miss instead of crashing callers
        return payload, round(age, 1)

    def set_cache(self, key: str, payload: Any, ttl_seconds: int = 900) -> None:
        now = time.time()
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, payload_json, expires_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(payload), now + ttl_seconds, now),
            )

    # --- Custom Line Override helpers ---
    def get_line_overrides(self, max_age_seconds: float = 86400.0) -> dict[str, dict[str, Any]]:
        cutoff = time.time() - max_age_seconds
        with self._session() as conn:
            # Only take a write lock when there is actually something to purge (this runs on
            # every slate/status request, so an unconditional DELETE serialized readers).
            has_expired = conn.execute(
                "SELECT 1 FROM line_overrides WHERE updated_at < ? LIMIT 1", (cutoff,)
            ).fetchone()
            if has_expired is not None:
                conn.execute("DELETE FROM line_overrides WHERE updated_at < ?", (cutoff,))
            rows = conn.execute(
                "SELECT override_key, line_value, contract_price, side, updated_at "
                "FROM line_overrides WHERE updated_at >= ?",
                (cutoff,),
            ).fetchall()
        return {
            str(r["override_key"]): {
                "override_key": str(r["override_key"]),
                "line_value": float(r["line_value"]),
                "contract_price": float(r["contract_price"]) if r["contract_price"] is not None else None,
                "side": str(r["side"]) if r["side"] is not None else None,
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        }

    def set_line_override(
        self,
        override_key: str,
        line_value: float,
        contract_price: float | None = None,
        side: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        norm_side = side.upper() if side and side.upper() in ("YES", "NO") else None
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO line_overrides (override_key, line_value, contract_price, side, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(override_key) DO UPDATE SET
                    line_value = excluded.line_value,
                    contract_price = excluded.contract_price,
                    side = excluded.side,
                    updated_at = excluded.updated_at
                """,
                (str(override_key), float(line_value), contract_price, norm_side, now),
            )
        return {
            "override_key": str(override_key),
            "line_value": float(line_value),
            "contract_price": contract_price,
            "side": norm_side,
            "updated_at": now,
        }

    def delete_line_override(self, override_key: str) -> bool:
        with self._session() as conn:
            cur = conn.execute(
                "DELETE FROM line_overrides WHERE override_key = ?",
                (str(override_key),),
            )
            return cur.rowcount > 0

    def clear_line_overrides(self) -> int:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM line_overrides")
            return int(cur.rowcount or 0)

    # --- Predictions Snapshot ---
    def save_predictions(self, picks: list[dict[str, Any]]) -> None:
        now = time.time()
        if not picks:
            return
        with self._session() as conn:
            conn.executemany(
                    """
                    INSERT INTO predictions_snapshot (
                        pick_id, slate_date, sport, event_id, event_name, start_time,
                        market_type, selection_label, player_name, line_value,
                        recommended_side, contract_price, fee_per_contract,
                        model_prob, market_prob, conservative_prob, net_edge,
                        ev_per_contract, roi_pct, fair_entry_max_price,
                        fair_midgame_exit_price, recommended_contracts,
                        recommended_outlay, confidence_score, confidence_tier,
                        drivers_json, injury_notes, created_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    ON CONFLICT(pick_id) DO UPDATE SET
                        selection_label = excluded.selection_label,
                        line_value = excluded.line_value,
                        recommended_side = excluded.recommended_side,
                        contract_price = excluded.contract_price,
                        fee_per_contract = excluded.fee_per_contract,
                        model_prob = excluded.model_prob,
                        market_prob = excluded.market_prob,
                        conservative_prob = excluded.conservative_prob,
                        net_edge = excluded.net_edge,
                        ev_per_contract = excluded.ev_per_contract,
                        roi_pct = excluded.roi_pct,
                        fair_entry_max_price = excluded.fair_entry_max_price,
                        fair_midgame_exit_price = excluded.fair_midgame_exit_price,
                        recommended_contracts = excluded.recommended_contracts,
                        recommended_outlay = excluded.recommended_outlay,
                        confidence_score = excluded.confidence_score,
                        confidence_tier = excluded.confidence_tier,
                        drivers_json = excluded.drivers_json,
                        injury_notes = excluded.injury_notes,
                        created_at = excluded.created_at
                    """,
                    [
                    (
                        p["pick_id"],
                        p["slate_date"],
                        p["sport"],
                        p["event_id"],
                        p["event_name"],
                        p["start_time"],
                        p["market_type"],
                        p["selection_label"],
                        p.get("player_name"),
                        p.get("line_value"),
                        p["recommended_side"],
                        p["contract_price"],
                        p["fee_per_contract"],
                        p["model_prob"],
                        p.get("market_prob"),
                        p["conservative_prob"],
                        p["net_edge"],
                        p["ev_per_contract"],
                        p["roi_pct"],
                        p["fair_entry_max_price"],
                        p["fair_midgame_exit_price"],
                        p["recommended_contracts"],
                        p["recommended_outlay"],
                        p["confidence_score"],
                        p["confidence_tier"],
                        json.dumps(p.get("drivers", [])),
                        p.get("injury_notes", ""),
                        now,
                    )
                    for p in picks
                    ],
                )

    def list_predictions(self, slate_date: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM predictions_snapshot"
        params: tuple[Any, ...] = ()
        if slate_date:
            query += " WHERE slate_date = ?"
            params = (slate_date,)
        query += " ORDER BY confidence_score DESC, net_edge DESC"
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["drivers"] = json.loads(item.pop("drivers_json", "[]"))
            out.append(item)
        return out

    # --- Unified Multi-Venue Trade Ledger ---
    @staticmethod
    def _normalize_venue(raw: str | None) -> str:
        s = str(raw or "DKEX").strip().upper()
        if s in ("DK", "DRAFTKINGS", "DRAFTKINGS SPORTSBOOK"):
            return "DRAFTKINGS"
        if s in ("FD", "FANDUEL", "FANDUEL SPORTSBOOK"):
            return "FANDUEL"
        return "DKEX"

    def log_trade(
        self,
        *,
        created_at: str,
        sport: str,
        event_name: str,
        market_type: str,
        selection_label: str,
        side: str,
        entry_price: float = 0.50,
        fee_per_contract: float = 0.015,
        contracts: int = 1,
        model_prob: float = 0.50,
        fair_exit_price: float = 0.50,
        notes: str = "",
        venue: str = "DKEX",
        bet_format: str | None = None,
        odds_american: int | None = None,
        stake: float | None = None,
        is_bonus_bet: bool = False,
        strategy_tag: str = "EV",
        group_id: str | None = None,
        entry_anchor_prob: float | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        params = self._prepare_trade_params(
            created_at=created_at,
            sport=sport,
            event_name=event_name,
            market_type=market_type,
            selection_label=selection_label,
            side=side,
            entry_price=entry_price,
            fee_per_contract=fee_per_contract,
            contracts=contracts,
            model_prob=model_prob,
            fair_exit_price=fair_exit_price,
            notes=notes,
            venue=venue,
            bet_format=bet_format,
            odds_american=odds_american,
            stake=stake,
            is_bonus_bet=is_bonus_bet,
            strategy_tag=strategy_tag,
            group_id=group_id,
            entry_anchor_prob=entry_anchor_prob,
            event_id=event_id,
        )
        with self._session() as conn:
            return self._insert_trade(conn, params)

    @classmethod
    def _prepare_trade_params(
        cls,
        *,
        created_at: str,
        sport: str,
        event_name: str,
        market_type: str,
        selection_label: str,
        side: str,
        entry_price: float = 0.50,
        fee_per_contract: float = 0.015,
        contracts: int = 1,
        model_prob: float = 0.50,
        fair_exit_price: float = 0.50,
        notes: str = "",
        venue: str = "DKEX",
        bet_format: str | None = None,
        odds_american: int | None = None,
        stake: float | None = None,
        is_bonus_bet: bool = False,
        strategy_tag: str = "EV",
        group_id: str | None = None,
        entry_anchor_prob: float | None = None,
        event_id: str | None = None,
    ) -> tuple[Any, ...]:
        """Validate & normalize a trade into INSERT parameters (raises ValueError before any write)."""
        norm_venue = cls._normalize_venue(venue)
        if bet_format is None:
            norm_format = "SPORTSBOOK" if norm_venue in ("DRAFTKINGS", "FANDUEL") or (
                odds_american is not None and stake is not None
            ) else "CONTRACT"
        else:
            norm_format = str(bet_format).strip().upper()

        norm_strategy = str(strategy_tag or "EV").strip().upper()

        if norm_format == "SPORTSBOOK":
            if odds_american is None or stake is None or float(stake) <= 0:
                raise ValueError("odds_american and positive stake are required for SPORTSBOOK trades.")
            am_int = int(round(float(odds_american)))
            if abs(am_int) < 100:
                raise ValueError("odds_american must be <= -100 or >= +100 for SPORTSBOOK trades.")
            dec = american_to_decimal(am_int)
            stake_val = round(float(stake), 2)
            total_cost = 0.0 if is_bonus_bet else stake_val
            pot_payout = (
                round(stake_val * (dec - 1.0), 2)
                if is_bonus_bet
                else round(stake_val * dec, 2)
            )
            eff_entry_px = round(1.0 / dec, 4)
            eff_fee = 0.0
            eff_contracts = 1
            eff_fair_exit = round(max(0.01, min(0.99, float(model_prob))), 4)
        else:
            am_int = odds_american
            stake_val = None
            eff_entry_px = float(entry_price)
            eff_fee = float(fee_per_contract)
            eff_contracts = int(contracts)
            total_cost = round(eff_contracts * (eff_entry_px + eff_fee), 4)
            pot_payout = round(eff_contracts * 1.0, 2)
            eff_fair_exit = float(fair_exit_price)

        anchor_val = (
            round(max(0.001, min(0.999, float(entry_anchor_prob))), 4)
            if entry_anchor_prob is not None
            else None
        )

        return (
            created_at,
            sport.upper(),
            event_name,
            market_type,
            selection_label,
            side.upper(),
            eff_entry_px,
            eff_fee,
            eff_contracts,
            total_cost,
            float(model_prob),
            eff_fair_exit,
            notes,
            norm_venue,
            norm_format,
            am_int,
            stake_val,
            pot_payout,
            1 if is_bonus_bet else 0,
            norm_strategy,
            group_id,
            anchor_val,
            str(event_id).strip() if event_id else None,
        )

    @staticmethod
    def _insert_trade(conn: sqlite3.Connection, params: tuple[Any, ...]) -> dict[str, Any]:
        cur = conn.execute(
            """
            INSERT INTO trades (
                created_at, sport, event_name, market_type, selection_label,
                side, entry_price, fee_per_contract, contracts, total_cost,
                model_prob, fair_exit_price, status, pnl, notes,
                venue, bet_format, odds_american, stake, potential_payout,
                is_bonus_bet, strategy_tag, group_id,
                entry_anchor_prob, event_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        row = conn.execute("SELECT * FROM trades WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)

    def log_trade_pair(
        self,
        leg_a: dict[str, Any],
        leg_b: dict[str, Any],
        *,
        group_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically log a paired two-leg strategy (Arbitrage, Middle, Bonus Bet Hedge)."""
        gid = group_id or f"pair_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        # Validate BOTH legs before writing, then insert in a single transaction so an invalid
        # or failing second leg can never leave an orphaned half-hedge in the ledger.
        params_a = self._prepare_trade_params(**{**leg_a, "group_id": gid})
        params_b = self._prepare_trade_params(**{**leg_b, "group_id": gid})
        with self._session() as conn:
            created_a = self._insert_trade(conn, params_a)
            created_b = self._insert_trade(conn, params_b)
        return [created_a, created_b]

    def update_trade(
        self,
        trade_id: int,
        *,
        status: str,
        exit_or_settle_price: float | None = None,
        exit_fee_per_contract: float = 0.0,
        closing_price: float | None = None,
        closing_odds_american: int | None = None,
        closing_opp_odds_american: int | None = None,
        closing_sharp_prob: float | None = None,
        cashout_amount: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        status_u = status.upper()
        with self._session() as conn:
            # Take the write lock up-front so the read-modify-write below cannot interleave
            # with a concurrent settle of the same trade.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,)).fetchone()
            if row is None:
                return None

            bet_fmt = str(row["bet_format"] or "CONTRACT").upper()
            contracts = int(row["contracts"])
            total_cost = float(row["total_cost"])
            is_bonus = bool(row["is_bonus_bet"])

            if bet_fmt == "SPORTSBOOK":
                stake_val = float(row["stake"] if row["stake"] is not None else total_cost)
                am_odds = int(row["odds_american"] if row["odds_american"] is not None else -110)
                dec = american_to_decimal(am_odds)
                cost_basis = 0.0 if is_bonus else stake_val
                exit_fee = 0.0

                if status_u == "WON":
                    profit = stake_val * (dec - 1.0)
                    settle_px = round(stake_val * (dec - 1.0) if is_bonus else stake_val * dec, 2)
                    pnl = round(profit, 2)
                elif status_u == "LOST":
                    settle_px = 0.0
                    pnl = round(-cost_basis, 2)
                elif status_u in ("PUSH", "VOID"):
                    settle_px = round(cost_basis, 2)
                    pnl = 0.0
                elif status_u in ("CASHOUT", "SOLD"):
                    co_val = cashout_amount if cashout_amount is not None else exit_or_settle_price
                    if co_val is None:
                        raise ValueError("cashout_amount required when status is CASHOUT")
                    settle_px = round(float(co_val), 2)
                    pnl = round(settle_px - cost_basis, 2)
                    status_u = "CASHOUT"
                else:
                    settle_px = None
                    pnl = 0.0
            else:
                if status_u == "WON":
                    settle_px = 1.0
                    exit_fee = 0.0  # Expiration settlement at $1.00 incurs no sell trade fee
                    gross_payout = contracts * 1.0
                    pnl = round(gross_payout - total_cost, 2)
                elif status_u == "LOST":
                    settle_px = 0.0
                    exit_fee = 0.0
                    pnl = round(-total_cost, 2)
                elif status_u in ("PUSH", "VOID"):
                    settle_px = round(float(row["entry_price"]), 4)
                    exit_fee = 0.0
                    pnl = 0.0
                elif status_u == "SOLD":
                    if exit_or_settle_price is None:
                        raise ValueError("exit_or_settle_price required when status is SOLD")
                    settle_px = float(exit_or_settle_price)
                    exit_fee = float(exit_fee_per_contract)
                    net_proceeds = contracts * max(0.0, settle_px - exit_fee)
                    pnl = round(net_proceeds - total_cost, 2)
                else:
                    settle_px = None
                    exit_fee = 0.0
                    pnl = 0.0

            new_closing = closing_price if closing_price is not None else row["closing_price"]
            new_closing_am = (
                int(closing_odds_american)
                if closing_odds_american is not None
                else row["closing_odds_american"]
            )
            new_closing_sharp = (
                round(max(0.001, min(0.999, float(closing_sharp_prob))), 4)
                if closing_sharp_prob is not None
                else row["closing_sharp_prob"]
            )
            new_closing_cap = row["closing_captured_at"]

            # If both sides of the closing market are supplied, Shin-normalize to strip vig!
            if (
                closing_odds_american is not None
                and closing_opp_odds_american is not None
                and new_closing_sharp is None
            ):
                from src.data.odds_client import devig_american_pair

                p_norm, _ = devig_american_pair(
                    float(closing_odds_american), float(closing_opp_odds_american), method="shin"
                )
                new_closing_sharp = round(p_norm, 4)
                new_closing = new_closing_sharp
                new_closing_cap = round(time.time(), 1)
            elif new_closing_sharp is not None and new_closing is None:
                new_closing = new_closing_sharp
                if new_closing_cap is None:
                    new_closing_cap = round(time.time(), 1)
            elif new_closing_am is not None and new_closing is None:
                new_closing = round(american_to_implied_prob(new_closing_am), 4)

            new_notes = notes if notes is not None else row["notes"]

            conn.execute(
                """
                UPDATE trades
                SET status = ?,
                    exit_or_settle_price = ?,
                    exit_fee_per_contract = ?,
                    closing_price = ?,
                    closing_odds_american = ?,
                    closing_sharp_prob = ?,
                    closing_captured_at = ?,
                    pnl = ?,
                    notes = ?
                WHERE id = ?
                """,
                (
                    status_u,
                    settle_px,
                    exit_fee,
                    new_closing,
                    new_closing_am,
                    new_closing_sharp,
                    new_closing_cap,
                    pnl,
                    new_notes,
                    trade_id,
                ),
            )
            updated = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,)).fetchone()
        return dict(updated)

    def delete_trade(self, trade_id: int) -> bool:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM trades WHERE id = ?", (trade_id,))
            return cur.rowcount > 0

    def list_trades(self, venue: str | None = None) -> list[dict[str, Any]]:
        with self._session() as conn:
            if venue and venue.upper() != "ALL":
                norm_v = self._normalize_venue(venue)
                rows = conn.execute(
                    "SELECT * FROM trades WHERE venue = ? ORDER BY id DESC",
                    (norm_v,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM trades ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _one_sided_significance(samples: list[float]) -> tuple[float | None, float | None, float | None]:
        """Return (std_dev, t_stat, one_sided_p_value) for testing mean(samples) > 0."""
        n = len(samples)
        if n < 2:
            return None, None, None
        mean = sum(samples) / n
        var = sum((x - mean) ** 2 for x in samples) / (n - 1)
        std = math.sqrt(max(0.0, var))
        if std < 1e-9:
            if mean > 0:
                return 0.0, 99.0, 0.0
            return 0.0, 0.0, 0.5
        t_stat = mean / (std / math.sqrt(n))
        # Normal upper-tail CDF via erfc (accurate for moderate-to-large n without scipy import overhead)
        p_val = 0.5 * math.erfc(t_stat / math.sqrt(2.0))
        return round(std, 4), round(t_stat, 2), round(p_val, 4)

    @staticmethod
    def _required_sample_size_1pct(sigma: float, edge: float) -> int | None:
        """One-sided 1% significance sample size: n = ceil((2.33 * sigma / edge)^2)."""
        if sigma <= 0.0 or edge <= 1e-5:
            return None
        return int(math.ceil((2.3263 * sigma / edge) ** 2))

    @classmethod
    def _summarize_trade_subset(
        cls, trades: list[dict[str, Any]], starting_bankroll: float
    ) -> dict[str, Any]:
        settled_statuses = ("WON", "LOST", "SOLD", "PUSH", "VOID", "CASHOUT")
        settled = [t for t in trades if t["status"] in settled_statuses]
        decided = [t for t in settled if t["status"] not in ("PUSH", "VOID")]
        open_trades = [t for t in trades if t["status"] == "OPEN"]
        realized_pnl = round(sum(float(t["pnl"]) for t in settled), 2)
        open_exposure = round(sum(float(t["total_cost"]) for t in open_trades), 2)
        total_settled_outlay = sum(
            float(t["total_cost"])
            for t in settled
            if t["status"] not in ("PUSH", "VOID")
        )
        wins = sum(1 for t in decided if float(t["pnl"]) > 0)
        hit_rate = round(wins / len(decided), 4) if decided else None
        expected_win_rate = (
            round(sum(float(t["model_prob"]) for t in decided) / len(decided), 4)
            if decided
            else None
        )
        roi_pct = (
            round(realized_pnl / total_settled_outlay, 4)
            if total_settled_outlay > 0
            else 0.0
        )

        # Raw & normalized fee-adjusted CLV metrics (Section 08: probability shift & price ratio)
        raw_clv_samples: list[float] = []
        net_clv_samples: list[float] = []
        price_ratio_samples: list[float] = []
        for t in trades:
            p_close_raw = t.get("closing_sharp_prob")
            if p_close_raw is None:
                p_close_raw = t.get("closing_price")
            if p_close_raw is None:
                continue
            p_close = float(p_close_raw)
            entry_px = float(t["entry_price"])
            bet_fmt = str(t.get("bet_format") or "CONTRACT").upper()
            fee = float(t.get("fee_per_contract") or 0.0) if bet_fmt == "CONTRACT" else 0.0
            all_in_entry = min(0.999, max(0.005, entry_px + fee))

            raw_clv_samples.append(p_close - entry_px)
            net_clv_samples.append(p_close - all_in_entry)
            # d_entry / d_close_fair - 1 = (1/all_in_entry) / (1/p_close) - 1 = p_close / all_in_entry - 1
            price_ratio_samples.append((p_close / all_in_entry) - 1.0)

        avg_clv_cents = (
            round((sum(raw_clv_samples) / len(raw_clv_samples)) * 100, 2)
            if raw_clv_samples
            else None
        )
        avg_clv_net_cents = (
            round((sum(net_clv_samples) / len(net_clv_samples)) * 100, 2)
            if net_clv_samples
            else None
        )
        avg_clv_prob_shift = (
            round(sum(net_clv_samples) / len(net_clv_samples), 4)
            if net_clv_samples
            else None
        )
        avg_clv_price_ratio = (
            round(sum(price_ratio_samples) / len(price_ratio_samples), 4)
            if price_ratio_samples
            else None
        )
        clv_positive_rate = (
            round(sum(1 for x in net_clv_samples if x > 0.0) / len(net_clv_samples), 4)
            if net_clv_samples
            else None
        )
        _, clv_t_stat, clv_p_val = cls._one_sided_significance(net_clv_samples)

        # Per-bet unit returns & sample-size significance diagnostics (Section 09)
        unit_returns: list[float] = []
        for t in decided:
            cost = float(t["total_cost"])
            if cost > 0:
                unit_returns.append(float(t["pnl"]) / cost)
        pnl_std, pnl_t_stat, pnl_p_val = cls._one_sided_significance(unit_returns)

        # Typical binary bet return std (~0.89 at -125) used as fallback until >=5 settled trades exist
        eff_sigma = pnl_std if (pnl_std is not None and len(unit_returns) >= 5) else 0.89
        # Use observed net CLV price ratio or ROI (whichever is positive) as reference edge; fallback 3%
        obs_edge = (
            avg_clv_price_ratio
            if (avg_clv_price_ratio is not None and avg_clv_price_ratio > 0.005)
            else (roi_pct if roi_pct > 0.005 else 0.03)
        )
        req_bets_1pct = cls._required_sample_size_1pct(eff_sigma, obs_edge)
        sample_adequacy_pct = (
            round(min(100.0, (len(decided) / req_bets_1pct) * 100.0), 1)
            if req_bets_1pct and req_bets_1pct > 0
            else 0.0
        )
        sample_benchmarks = {
            "edge_1pct": cls._required_sample_size_1pct(eff_sigma, 0.01),
            "edge_2pct": cls._required_sample_size_1pct(eff_sigma, 0.02),
            "edge_3pct": cls._required_sample_size_1pct(eff_sigma, 0.03),
            "edge_5pct": cls._required_sample_size_1pct(eff_sigma, 0.05),
        }

        return {
            "starting_bankroll": round(starting_bankroll, 2),
            "current_bankroll": round(starting_bankroll + realized_pnl, 2),
            "realized_pnl": realized_pnl,
            "open_exposure": open_exposure,
            "open_trades_count": len(open_trades),
            "settled_trades_count": len(settled),
            "decided_trades_count": len(decided),
            "hit_rate": hit_rate,
            "expected_win_rate": expected_win_rate,
            "roi_pct": roi_pct,
            "avg_clv_cents": avg_clv_cents,
            "avg_clv_net_cents": avg_clv_net_cents,
            "avg_clv_prob_shift": avg_clv_prob_shift,
            "avg_clv_price_ratio": avg_clv_price_ratio,
            "clv_sample_count": len(net_clv_samples),
            "clv_positive_rate": clv_positive_rate,
            "clv_t_stat": clv_t_stat,
            "clv_p_value": clv_p_val,
            "pnl_return_std": pnl_std,
            "pnl_t_stat": pnl_t_stat,
            "pnl_p_value": pnl_p_val,
            "required_bets_1pct": req_bets_1pct,
            "sample_adequacy_pct": sample_adequacy_pct,
            "sample_benchmarks": sample_benchmarks,
        }

    def ledger_summary(
        self,
        starting_bankroll: float,
        *,
        dk_bankroll: float | None = None,
        fd_bankroll: float | None = None,
    ) -> dict[str, Any]:
        trades = self.list_trades()
        overall = self._summarize_trade_subset(trades, starting_bankroll)

        dk_start = dk_bankroll if dk_bankroll is not None else round(starting_bankroll * 0.5, 2)
        fd_start = fd_bankroll if fd_bankroll is not None else round(starting_bankroll * 0.5, 2)

        by_venue = {
            "DRAFTKINGS": self._summarize_trade_subset(
                [t for t in trades if str(t.get("venue") or "DKEX").upper() == "DRAFTKINGS"],
                dk_start,
            ),
            "FANDUEL": self._summarize_trade_subset(
                [t for t in trades if str(t.get("venue") or "DKEX").upper() == "FANDUEL"],
                fd_start,
            ),
            "DKEX": self._summarize_trade_subset(
                [t for t in trades if str(t.get("venue") or "DKEX").upper() == "DKEX"],
                starting_bankroll,
            ),
        }
        overall["by_venue"] = by_venue
        return overall

    # --- Phase 2: Odds History Archiving & Automated Normalized CLV Capture ---

    def record_odds_snapshot(
        self,
        sport: str,
        odds_events: list[dict[str, Any]],
        *,
        recorded_at: float | None = None,
        min_interval_seconds: float = 120.0,
    ) -> int:
        """
        Archive de-vigged h2h, spreads, and totals per bookmaker into `odds_history` so every
        live Odds API refresh builds a timestamped open-to-close dataset for CLV & line-move analysis.
        Throttled per (sport, odds_event_id) by `min_interval_seconds` to keep DB size lean.
        """
        if not odds_events:
            return 0

        from src.data.odds_client import (
            SHARP_BOOK_KEYS,
            _safe_american,
            _safe_point,
            _teams_match,
            devig_pair_diagnostics,
        )

        sport_u = sport.upper()
        now_ts = round(time.time(), 1) if recorded_at is None else float(recorded_at)
        rows_to_insert: list[tuple[Any, ...]] = []

        with self._session() as conn:
            last_by_event: dict[str, float] = {}
            if min_interval_seconds > 0.0:
                existing = conn.execute(
                    "SELECT odds_event_id, MAX(recorded_at) AS last_ts "
                    "FROM odds_history WHERE sport = ? GROUP BY odds_event_id",
                    (sport_u,),
                ).fetchall()
                last_by_event = {
                    str(r["odds_event_id"]): float(r["last_ts"])
                    for r in existing
                    if r["last_ts"] is not None
                }

            for ev in odds_events:
                if not isinstance(ev, dict):
                    continue
                ev_id = str(ev.get("id") or "").strip()
                home_team = str(ev.get("home_team") or "").strip()
                away_team = str(ev.get("away_team") or "").strip()
                commence = str(ev.get("commence_time") or "").strip()
                if not ev_id or not home_team or not away_team:
                    continue
                if min_interval_seconds > 0.0:
                    prev_ts = last_by_event.get(ev_id)
                    if prev_ts is not None and (now_ts - prev_ts) < min_interval_seconds:
                        continue

                for book in (ev.get("bookmakers") or []):
                    bkey = str(book.get("key", "")).lower()
                    if not bkey:
                        continue
                    is_sharp = 1 if bkey in SHARP_BOOK_KEYS else 0

                    for mkt in (book.get("markets") or []):
                        mkey = str(mkt.get("key") or "").lower()
                        outcomes = mkt.get("outcomes") or []
                        if len(outcomes) != 2 or mkey not in ("h2h", "spreads", "totals"):
                            continue

                        line_val: float | None = None
                        if mkey in ("h2h", "spreads"):
                            out_a = next(
                                (o for o in outcomes if _teams_match(str(o.get("name", "")), home_team)),
                                None,
                            )
                            out_b = next((o for o in outcomes if o is not out_a), None)
                            if mkey == "spreads":
                                line_val = _safe_point(out_a.get("point")) if out_a else None
                                if line_val is None:
                                    continue
                        else:
                            out_a = next(
                                (o for o in outcomes if str(o.get("name", "")).lower() == "over"),
                                None,
                            )
                            out_b = next(
                                (o for o in outcomes if str(o.get("name", "")).lower() == "under"),
                                None,
                            )
                            line_val = _safe_point(out_a.get("point")) if out_a else None
                            if line_val is None:
                                continue

                        px_a = _safe_american(out_a.get("price")) if out_a else None
                        px_b = _safe_american(out_b.get("price")) if out_b else None
                        if px_a is None or px_b is None:
                            continue

                        qa = american_to_implied_prob(px_a)
                        qb = american_to_implied_prob(px_b)
                        diag = devig_pair_diagnostics(qa, qb)
                        rows_to_insert.append(
                            (
                                now_ts,
                                sport_u,
                                ev_id,
                                home_team,
                                away_team,
                                commence,
                                mkey,
                                bkey,
                                is_sharp,
                                line_val,
                                int(round(px_a)),
                                int(round(px_b)),
                                round(float(diag["shin_a"]), 5),
                                round(float(diag["method_spread"]), 5),
                                round(float(diag["overround"]), 5),
                            )
                        )

            if rows_to_insert:
                conn.executemany(
                    """
                    INSERT INTO odds_history (
                        recorded_at, sport, odds_event_id, home_team, away_team,
                        commence_time, market_type, book_key, is_sharp, line_value,
                        price_a, price_b, devig_prob_a, devig_method_spread, overround
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
        return len(rows_to_insert)

    def get_latest_prestart_sharp_close(
        self,
        *,
        sport: str,
        home_team: str,
        away_team: str,
        market_type: str = "h2h",
        commence_cutoff_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """
        Retrieve the latest normalized sharp consensus snapshot recorded prior to game start
        for a matchup + market from `odds_history`. Prioritizes genuine sharp books (`is_sharp=1`).
        """
        from src.data.odds_client import BOOK_SHARPNESS_WEIGHTS

        sport_u = sport.upper()
        mkey = market_type.lower()
        params: list[Any] = [sport_u, home_team, away_team, mkey]
        cutoff_clause = ""
        if commence_cutoff_ts is not None:
            cutoff_clause = " AND recorded_at <= ?"
            params.append(float(commence_cutoff_ts))

        with self._session() as conn:
            latest_row = conn.execute(
                f"SELECT MAX(recorded_at) AS max_ts FROM odds_history "
                f"WHERE sport = ? AND home_team = ? AND away_team = ? AND market_type = ?{cutoff_clause}",
                tuple(params),
            ).fetchone()
            if latest_row is None or latest_row["max_ts"] is None:
                return None
            max_ts = float(latest_row["max_ts"])
            rows = conn.execute(
                "SELECT book_key, is_sharp, line_value, devig_prob_a, devig_method_spread, recorded_at "
                "FROM odds_history "
                "WHERE sport = ? AND home_team = ? AND away_team = ? AND market_type = ? "
                "AND recorded_at >= ? AND recorded_at <= ?",
                (sport_u, home_team, away_team, mkey, max_ts - 5.0, max_ts),
            ).fetchall()

        if not rows:
            return None

        sharp_rows = [r for r in rows if int(r["is_sharp"]) == 1]
        non_dkfd_rows = [
            r for r in rows if str(r["book_key"]).lower() not in ("draftkings", "fanduel")
        ]
        pool = sharp_rows if sharp_rows else (non_dkfd_rows if non_dkfd_rows else rows)

        w_num, w_den = 0.0, 0.0
        lines: list[float] = []
        for r in pool:
            bkey = str(r["book_key"]).lower()
            w = BOOK_SHARPNESS_WEIGHTS.get(bkey, 1.0)
            w_num += w * float(r["devig_prob_a"])
            w_den += w
            if r["line_value"] is not None:
                lines.append(float(r["line_value"]))

        if w_den <= 0.0:
            return None

        return {
            "closing_prob_a": round(w_num / w_den, 4),
            "closing_line": round(sum(lines) / len(lines), 2) if lines else None,
            "captured_at": max_ts,
            "source_tier": "SHARP" if sharp_rows else ("RETAIL_EX_DKFD" if non_dkfd_rows else "ALL_BOOKS"),
            "books_used": len(pool),
        }

    def get_odds_history_stats(self) -> dict[str, Any]:
        with self._session() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total_rows, "
                "COUNT(DISTINCT odds_event_id) AS events_tracked, "
                "SUM(CASE WHEN is_sharp = 1 THEN 1 ELSE 0 END) AS sharp_rows, "
                "MAX(recorded_at) AS last_recorded_at "
                "FROM odds_history"
            ).fetchone()
        total = int(row["total_rows"] or 0) if row else 0
        sharp = int(row["sharp_rows"] or 0) if row else 0
        return {
            "total_snapshots": total,
            "events_tracked": int(row["events_tracked"] or 0) if row else 0,
            "sharp_snapshots": sharp,
            "sharp_coverage_pct": round((sharp / total) * 100.0, 1) if total > 0 else 0.0,
            "last_recorded_at": float(row["last_recorded_at"]) if (row and row["last_recorded_at"]) else None,
        }

    @staticmethod
    def _closing_prob_for_pick_side(
        *,
        market_type: str,
        side: str,
        selection_label: str,
        home_abbr: str,
        away_abbr: str,
        sharp_home_win_prob: float | None,
        sharp_home_cover_prob: float | None,
        sharp_over_prob: float | None,
    ) -> float | None:
        mt = str(market_type or "").lower()
        sd = str(side or "").upper()
        lbl = str(selection_label or "").upper()

        if "moneyline" in mt or "winner" in mt or "h2h" in mt:
            if sharp_home_win_prob is None:
                return None
            ph = max(0.005, min(0.995, float(sharp_home_win_prob)))
            if sd in ("YES", "HOME"):
                return ph
            if sd in ("NO", "AWAY"):
                return 1.0 - ph
            if home_abbr and home_abbr.upper() in lbl.split():
                return ph
            if away_abbr and away_abbr.upper() in lbl.split():
                return 1.0 - ph
            return None

        if "spread" in mt:
            if sharp_home_cover_prob is None:
                return None
            pc = max(0.005, min(0.995, float(sharp_home_cover_prob)))
            if sd in ("YES", "HOME"):
                return pc
            if sd in ("NO", "AWAY"):
                return 1.0 - pc
            return None

        if "total" in mt:
            if sharp_over_prob is None:
                return None
            po = max(0.005, min(0.995, float(sharp_over_prob)))
            if sd in ("YES", "OVER"):
                return po
            if sd in ("NO", "UNDER"):
                return 1.0 - po
            return None

        return None

    def capture_closing_line_for_event(
        self,
        *,
        sport: str,
        event_id: str | None = None,
        event_name: str = "",
        home_abbr: str = "",
        away_abbr: str = "",
        sharp_home_win_prob: float | None = None,
        sharp_home_cover_prob: float | None = None,
        sharp_over_prob: float | None = None,
        captured_at: float | None = None,
    ) -> dict[str, int]:
        """
        Stamp normalized pre-start sharp closing probabilities onto matching `predictions_snapshot`
        rows and `trades` rows that do not yet have a captured closing price.
        """
        sport_u = sport.upper()
        now_ts = round(time.time(), 1) if captured_at is None else float(captured_at)
        preds_updated = 0
        trades_updated = 0
        ev_id_str = str(event_id or "").strip()
        ev_name_low = str(event_name or "").strip().lower()
        short_low = f"{away_abbr} @ {home_abbr}".lower() if (away_abbr and home_abbr) else ""

        with self._session() as conn:
            # 1. Update predictions_snapshot rows missing closing_sharp_prob
            pred_rows = conn.execute(
                "SELECT pick_id, event_id, event_name, market_type, selection_label, "
                "recommended_side, contract_price, fee_per_contract "
                "FROM predictions_snapshot "
                "WHERE sport = ? AND closing_sharp_prob IS NULL",
                (sport_u,),
            ).fetchall()

            for pr in pred_rows:
                row_eid = str(pr["event_id"] or "").strip()
                row_ename = str(pr["event_name"] or "").strip().lower()
                matched = (
                    (ev_id_str and row_eid == ev_id_str)
                    or (ev_name_low and row_ename == ev_name_low)
                    or (short_low and short_low in row_ename)
                )
                if not matched:
                    continue
                p_close = self._closing_prob_for_pick_side(
                    market_type=str(pr["market_type"]),
                    side=str(pr["recommended_side"]),
                    selection_label=str(pr["selection_label"]),
                    home_abbr=home_abbr,
                    away_abbr=away_abbr,
                    sharp_home_win_prob=sharp_home_win_prob,
                    sharp_home_cover_prob=sharp_home_cover_prob,
                    sharp_over_prob=sharp_over_prob,
                )
                if p_close is None:
                    continue
                all_in_entry = min(
                    0.999, max(0.005, float(pr["contract_price"]) + float(pr["fee_per_contract"] or 0.0))
                )
                clv_shift = round(p_close - all_in_entry, 4)
                clv_ratio = round((p_close / all_in_entry) - 1.0, 4)
                conn.execute(
                    "UPDATE predictions_snapshot "
                    "SET closing_sharp_prob = ?, closing_captured_at = ?, "
                    "clv_prob_shift = ?, clv_price_ratio = ? "
                    "WHERE pick_id = ?",
                    (round(p_close, 4), now_ts, clv_shift, clv_ratio, pr["pick_id"]),
                )
                preds_updated += 1

            # 2. Update trades missing closing_sharp_prob
            trade_rows = conn.execute(
                "SELECT id, event_id, event_name, market_type, selection_label, side, closing_price "
                "FROM trades "
                "WHERE sport = ? AND closing_sharp_prob IS NULL",
                (sport_u,),
            ).fetchall()

            for tr in trade_rows:
                row_eid = str(tr["event_id"] or "").strip()
                row_ename = str(tr["event_name"] or "").strip().lower()
                matched = (
                    (ev_id_str and row_eid and row_eid == ev_id_str)
                    or (ev_name_low and row_ename == ev_name_low)
                    or (short_low and (row_ename == short_low or short_low in row_ename))
                )
                if not matched:
                    continue
                p_close = self._closing_prob_for_pick_side(
                    market_type=str(tr["market_type"]),
                    side=str(tr["side"]),
                    selection_label=str(tr["selection_label"]),
                    home_abbr=home_abbr,
                    away_abbr=away_abbr,
                    sharp_home_win_prob=sharp_home_win_prob,
                    sharp_home_cover_prob=sharp_home_cover_prob,
                    sharp_over_prob=sharp_over_prob,
                )
                if p_close is None:
                    continue
                p_close_r = round(p_close, 4)
                new_closing_px = tr["closing_price"] if tr["closing_price"] is not None else p_close_r
                conn.execute(
                    "UPDATE trades "
                    "SET closing_sharp_prob = ?, closing_captured_at = ?, closing_price = ? "
                    "WHERE id = ?",
                    (p_close_r, now_ts, new_closing_px, tr["id"]),
                )
                trades_updated += 1

        return {"predictions_updated": preds_updated, "trades_updated": trades_updated}

    def predictions_clv_summary(self, sport: str | None = None) -> dict[str, Any]:
        """Summarize automated normalized CLV across all saved predictions_snapshot picks."""
        query = (
            "SELECT sport, market_type, confidence_tier, contract_price, fee_per_contract, "
            "model_prob, closing_sharp_prob, clv_prob_shift, clv_price_ratio "
            "FROM predictions_snapshot WHERE closing_sharp_prob IS NOT NULL"
        )
        params: tuple[Any, ...] = ()
        if sport and sport.lower() != "all":
            query += " AND sport = ?"
            params = (sport.upper(),)

        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
            total_saved = conn.execute(
                "SELECT COUNT(*) AS cnt FROM predictions_snapshot"
                + (" WHERE sport = ?" if params else ""),
                params,
            ).fetchone()

        shifts = [float(r["clv_prob_shift"]) for r in rows if r["clv_prob_shift"] is not None]
        ratios = [float(r["clv_price_ratio"]) for r in rows if r["clv_price_ratio"] is not None]
        _, t_stat, p_val = self._one_sided_significance(shifts)

        return {
            "total_predictions_saved": int(total_saved["cnt"] or 0) if total_saved else 0,
            "captured_count": len(shifts),
            "avg_clv_prob_shift": round(sum(shifts) / len(shifts), 4) if shifts else None,
            "avg_clv_cents": round((sum(shifts) / len(shifts)) * 100.0, 2) if shifts else None,
            "avg_clv_price_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
            "positive_clv_rate": (
                round(sum(1 for x in shifts if x > 0.0) / len(shifts), 4) if shifts else None
            ),
            "clv_t_stat": t_stat,
            "clv_p_value": p_val,
            "odds_history": self.get_odds_history_stats(),
        }
