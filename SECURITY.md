# Security and privacy

This repository is an academic prototype intended for local demonstration with sample data.

## Changes in this release

- Removed the hardcoded administrator password and Flask secret from the source.
- Administrator login is disabled until `ADMIN_PASSWORD` is configured.
- Patient passwords use Werkzeug's adaptive password hashing. A legacy SHA-256 password hash is upgraded after a successful login.
- Patient record reads and writes are restricted to the signed-in patient. The administrator patient-list route requires an administrator session.
- Socket.IO connections and patient/admin rooms require an authenticated session. Patient connections are tracked per socket session so closing one browser tab does not clear another tab’s active simulated feed.
- Removed wildcard CORS and disabled Flask debug mode by default.
- The server binds to `127.0.0.1` by default.
- Removed the catch-all route that exposed arbitrary files from the project directory.
- Excluded local databases, logs, environment files and generated patient data from the release.

The old Git history is not included because earlier commits contained hardcoded credentials. If those credentials were ever used outside a local demonstration, replace them anywhere they may still be active.

## Before deployment

These changes are a safer baseline for local use, not a production security certification. A public or multi-user deployment would still need a professional security review, CSRF protection, rate limiting, secure account recovery, database migrations, audit logging, managed secrets, HTTPS, dependency scanning and broader authorization tests.

Do not enter real patient information. Do not expose the development server to the public internet. Do not use predictions for diagnosis, treatment or clinical decisions.
