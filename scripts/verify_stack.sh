#!/bin/sh
# Run from the repository root. Keep test volumes and credentials separate from local development.
set -eu
project="ledger-test-$$"
config=$(mktemp)
export LEDGER_TEST_ENV="$config"
trap 'docker compose --env-file "$config" -p "$project" -f docker-compose.yml -f scripts/compose.test.yml down -v; rm -f "$config"' EXIT
cat > "$config" <<'ENV'
GOOGLE_API_KEY=ci-placeholder
JWT_SECRET=disposable-stack-test-secret-123456
POSTGRES_PASSWORD=disposable-stack-test-password
ENV
compose() {
  docker compose --env-file "$config" -p "$project" -f docker-compose.yml -f scripts/compose.test.yml "$@"
}
compose up --build --wait --wait-timeout 180
compose exec -T api python -c "import urllib.request as u; print(u.urlopen('http://localhost:8080/ready').read())"
compose exec -T api python - < scripts/smoke_stack.py
