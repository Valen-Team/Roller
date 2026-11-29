from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic OpenCode session.")
    parser.add_argument("directory", type=Path, help="Existing scratch directory")
    args = parser.parse_args()

    db_path = args.directory / "opencode.db"
    try:
        db_path.touch(exist_ok=False)
    except FileExistsError:
        parser.error(f"{db_path} already exists")
    except FileNotFoundError:
        parser.error(f"Directory does not exist: {args.directory}")
    except NotADirectoryError:
        parser.error(f"Not a directory: {args.directory}")

    project_id = "demo-project"
    directory = "opencode-demo"
    session_id = "demo-session"
    user_id = "demo-user"
    assistant_id = "demo-assistant"
    started = 1762000010000
    user_time = 1762000010100
    assistant_time = 1762000011000
    completed = 1762000012000

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE project (id TEXT PRIMARY KEY, worktree TEXT);
            CREATE TABLE session (
                id TEXT PRIMARY KEY,
                project_id TEXT,
                parent_id TEXT,
                directory TEXT,
                title TEXT,
                version TEXT,
                time_created INTEGER,
                time_updated INTEGER
            );
            CREATE TABLE message (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                time_created INTEGER,
                time_updated INTEGER,
                data TEXT
            );
            CREATE TABLE part (
                id TEXT PRIMARY KEY,
                message_id TEXT,
                session_id TEXT,
                time_created INTEGER,
                time_updated INTEGER,
                data TEXT
            );
            """
        )
        conn.execute("INSERT INTO project VALUES (?, ?)", (project_id, directory))
        conn.execute(
            "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                project_id,
                None,
                directory,
                "Demo greeting",
                "1.0.0",
                started,
                completed,
            ),
        )
        conn.execute(
            "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
            (
                user_id,
                session_id,
                user_time,
                user_time,
                json.dumps({"role": "user", "time": {"created": user_time}}),
            ),
        )
        conn.execute(
            "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
            (
                assistant_id,
                session_id,
                assistant_time,
                completed,
                json.dumps(
                    {
                        "role": "assistant",
                        "modelID": "demo-model",
                        "finish": "stop",
                        "time": {"created": assistant_time, "completed": completed},
                        "tokens": {"input": 5, "output": 3, "total": 8},
                    }
                ),
            ),
        )
        conn.execute(
            "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
            (
                "demo-user-text",
                user_id,
                session_id,
                user_time,
                user_time,
                json.dumps({"type": "text", "text": "Hi"}),
            ),
        )
        conn.execute(
            "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
            (
                "demo-assistant-text",
                assistant_id,
                session_id,
                assistant_time + 100,
                completed,
                json.dumps({"type": "text", "text": "Hello"}),
            ),
        )


if __name__ == "__main__":
    main()
