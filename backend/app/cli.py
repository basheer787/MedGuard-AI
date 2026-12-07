import argparse
from getpass import getpass

from sqlalchemy import select

from app.core.security import hash_password
from app.db.session import SessionLocal
from app.models.user import User
from app.schemas.auth import normalize_email
from app.services.audit import record_audit


def create_admin() -> None:
    email = normalize_email(input("Administrator email: "))
    display_name = input("Display name: ").strip()
    if len(display_name) < 2:
        raise SystemExit("Display name must contain at least 2 characters.")
    password = getpass("Password (at least 12 characters): ")
    confirmation = getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords did not match.")
    if len(password) < 12:
        raise SystemExit("Password must contain at least 12 characters.")

    with SessionLocal() as db:
        if db.scalar(select(User).where(User.email == email)):
            raise SystemExit("An account with this email already exists.")
        user = User(email=email, display_name=display_name, password_hash=hash_password(password), role="administrator")
        db.add(user)
        db.flush()
        record_audit(db, user_id=user.id, action="account.admin_bootstrapped", resource_type="user", resource_id=user.id)
        db.commit()
        print(f"Administrator account created for {email}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedGuard AI local administration")
    parser.add_argument("command", choices=["create-admin"])
    args = parser.parse_args()
    if args.command == "create-admin":
        create_admin()


if __name__ == "__main__":
    main()
