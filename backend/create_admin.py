from __future__ import annotations

import getpass
import sqlite3

from backend.database import initialize_database, connect
from backend.security import hash_password, normalize_email, password_is_valid, validate_email


def main() -> None:
    initialize_database()
    email = normalize_email(input("Administrator email: "))
    if not validate_email(email):
        raise SystemExit("Enter a valid email address.")
    full_name = input("Administrator name: ").strip()
    password = getpass.getpass("Password (12+ characters, including a digit): ")
    if not password_is_valid(password):
        raise SystemExit("Password must be at least 12 characters and include a digit.")
    with connect() as connection:
        try:
            connection.execute(
                "INSERT INTO users (email, full_name, password_hash, role) VALUES (?, ?, ?, 'administrator')",
                (email, full_name, hash_password(password)),
            )
        except sqlite3.IntegrityError as error:
            raise SystemExit("That email is already registered.") from error
        connection.execute(
            "INSERT INTO activity_logs (action, target, detail) VALUES ('admin_created', ?, 'CLI bootstrap')",
            (email,),
        )
    print("Administrator account created.")


if __name__ == "__main__":
    main()