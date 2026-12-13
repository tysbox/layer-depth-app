#!/bin/zsh
# GenLayer launcher: prepares the runtime environment, starts Streamlit and opens the browser.

set -u

RESOURCE_DIR="$(cd "$(dirname "$0")" && pwd)"
SUPPORT_DIR="$HOME/Library/Application Support/GenLayer"
LOG_DIR="$HOME/Library/Logs"
LOG_FILE="$LOG_DIR/GenLayer.log"
PORT_FILE="$SUPPORT_DIR/port"
PID_FILE="$SUPPORT_DIR/server.pid"
WORKSPACE_DIR="$HOME/Library/Mobile Documents/com~apple~CloudDocs/app.GenLayer"
SUPPORT_VENV="$SUPPORT_DIR/.venv"
WORKSPACE_VENV="$WORKSPACE_DIR/.venv"
VENV_DIR="$SUPPORT_VENV"
PYTHON_BIN="$VENV_DIR/bin/python"
STREAMLIT_BIN="$VENV_DIR/bin/streamlit"

mkdir -p "$SUPPORT_DIR" "$LOG_DIR"

log() {
	printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >> "$LOG_FILE"
}

copy_if_newer() {
	local src="$1" dst="$2"
	[[ -f "$src" ]] || return 0
	if [[ ! -f "$dst" ]] || [[ "$src" -nt "$dst" ]]; then
		cp -f "$src" "$dst"
	fi
}

# --- Sync application sources (workspace copy wins, bundle copy is fallback) ---
APP_SOURCE="$RESOURCE_DIR/app.py"
[[ -f "$WORKSPACE_DIR/app.py" ]] && APP_SOURCE="$WORKSPACE_DIR/app.py"
copy_if_newer "$APP_SOURCE" "$SUPPORT_DIR/app.py"

# depth_engine.py は app.py から `from depth_engine import ...` で参照される
# ローカルモジュールのため、実行ディレクトリへ必ず同期する。
DEPTH_ENGINE_SOURCE="$RESOURCE_DIR/depth_engine.py"
[[ -f "$WORKSPACE_DIR/depth_engine.py" ]] && DEPTH_ENGINE_SOURCE="$WORKSPACE_DIR/depth_engine.py"
copy_if_newer "$DEPTH_ENGINE_SOURCE" "$SUPPORT_DIR/depth_engine.py"

UI_THEME_SOURCE="$RESOURCE_DIR/ui_theme.py"
[[ -f "$WORKSPACE_DIR/ui_theme.py" ]] && UI_THEME_SOURCE="$WORKSPACE_DIR/ui_theme.py"
copy_if_newer "$UI_THEME_SOURCE" "$SUPPORT_DIR/ui_theme.py"

copy_if_newer "$RESOURCE_DIR/requirements.txt" "$SUPPORT_DIR/requirements.txt"
copy_if_newer "$RESOURCE_DIR/presets.json" "$SUPPORT_DIR/presets.json"

# --- Ensure the Python environment exists ---
# Prefer the workspace virtual environment when it is healthy; otherwise create
# an independent environment under Application Support so the installed app
# keeps working even if the iCloud workspace is moved or unavailable.
if [[ -x "$WORKSPACE_VENV/bin/python" ]] && "$WORKSPACE_VENV/bin/python" -c "import streamlit, torch, transformers" >> "$LOG_FILE" 2>&1; then
	VENV_DIR="$WORKSPACE_VENV"
	PYTHON_BIN="$VENV_DIR/bin/python"
	STREAMLIT_BIN="$VENV_DIR/bin/streamlit"
	log "Using workspace virtual environment: $VENV_DIR"
elif [[ -x "$SUPPORT_VENV/bin/python" ]] && "$SUPPORT_VENV/bin/python" -c "import streamlit, torch, transformers" >> "$LOG_FILE" 2>&1; then
	VENV_DIR="$SUPPORT_VENV"
	PYTHON_BIN="$VENV_DIR/bin/python"
	STREAMLIT_BIN="$VENV_DIR/bin/streamlit"
	log "Using support virtual environment: $VENV_DIR"
else
	BASE_PYTHON=""
	for candidate in /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
		if [[ -x "$candidate" ]]; then
			BASE_PYTHON="$candidate"
			break
		fi
	done
	if [[ -z "$BASE_PYTHON" ]]; then
		log "ERROR: Python 3 interpreter not found"
		echo "Python 3が見つかりません。" >&2
		exit 1
	fi
	log "Creating virtual environment with $BASE_PYTHON"
	rm -rf "$SUPPORT_VENV"
	"$BASE_PYTHON" -m venv "$SUPPORT_VENV" >> "$LOG_FILE" 2>&1 || {
		log "ERROR: failed to create virtual environment"
		echo "仮想環境を作成できませんでした。" >&2
		exit 1
	}
	VENV_DIR="$SUPPORT_VENV"
	PYTHON_BIN="$VENV_DIR/bin/python"
	STREAMLIT_BIN="$VENV_DIR/bin/streamlit"
fi

if [[ ! -x "$STREAMLIT_BIN" ]] || ! "$PYTHON_BIN" -c "import streamlit, torch, transformers" >> "$LOG_FILE" 2>&1; then
	log "Installing Python dependencies"
	if [[ -x "$HOME/.local/bin/uv" ]]; then
		"$HOME/.local/bin/uv" pip install --python "$PYTHON_BIN" -r "$SUPPORT_DIR/requirements.txt" >> "$LOG_FILE" 2>&1
	else
		"$PYTHON_BIN" -m pip install --upgrade pip >> "$LOG_FILE" 2>&1
		"$PYTHON_BIN" -m pip install -r "$SUPPORT_DIR/requirements.txt" >> "$LOG_FILE" 2>&1
	fi
	if [[ $? -ne 0 ]]; then
		log "ERROR: dependency installation failed"
		echo "依存パッケージのインストールに失敗しました。" >&2
		exit 1
	fi
fi

# PSD export requires pytoshop and its six dependency even when the core
# application dependencies are already installed in an existing environment.
if ! "$PYTHON_BIN" -c "import pytoshop, six" >> "$LOG_FILE" 2>&1; then
	log "Installing missing PSD dependencies"
	if [[ -x "$HOME/.local/bin/uv" ]]; then
		if ! "$HOME/.local/bin/uv" pip install --python "$PYTHON_BIN" "pytoshop>=1.2.0" "six>=1.16.0" >> "$LOG_FILE" 2>&1; then
			log "ERROR: PSD dependency installation failed"
			echo "PSD出力の依存パッケージ pytoshop / six のインストールに失敗しました。ログ: $LOG_FILE" >&2
			exit 1
		fi
	else
		if ! "$PYTHON_BIN" -m pip install "pytoshop>=1.2.0" "six>=1.16.0" >> "$LOG_FILE" 2>&1; then
			log "ERROR: PSD dependency installation failed"
			echo "PSD出力の依存パッケージ pytoshop / six のインストールに失敗しました。ログ: $LOG_FILE" >&2
			exit 1
		fi
	fi
fi

# --- Reuse an already running server ---
if [[ -f "$PID_FILE" ]]; then
	OLD_PID="$(cat "$PID_FILE" 2>/dev/null)"
	OLD_PORT="$(cat "$PORT_FILE" 2>/dev/null || echo 8501)"
	if [[ -n "$OLD_PID" ]] && /bin/kill -0 "$OLD_PID" 2>/dev/null && /usr/bin/curl -fsS "http://127.0.0.1:${OLD_PORT}/_stcore/health" > /dev/null 2>&1; then
		log "Server already running on port $OLD_PORT"
		[[ "${GENLAYER_NO_OPEN:-0}" == "1" ]] || /usr/bin/open "http://127.0.0.1:${OLD_PORT}"
		exit 0
	fi
fi

# --- Pick a free port ---
PORT=""
for candidate_port in 8501 8502 8503 8504 8505 8506 8507 8508 8509 8510; do
	if ! /usr/sbin/lsof -nP -iTCP:"$candidate_port" -sTCP:LISTEN > /dev/null 2>&1; then
		PORT="$candidate_port"
		break
	fi
done
if [[ -z "$PORT" ]]; then
	log "ERROR: no free port available"
	echo "使用可能なポートが見つかりません。" >&2
	exit 1
fi

# --- Start Streamlit ---
cd "$SUPPORT_DIR" || exit 1
log "Starting Streamlit on port $PORT"
/usr/bin/nohup "$STREAMLIT_BIN" run "$SUPPORT_DIR/app.py" \
	--server.headless true \
	--server.address 127.0.0.1 \
	--server.port "$PORT" \
	--browser.gatherUsageStats false \
	>> "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "$PORT" > "$PORT_FILE"

# --- Wait until the server is ready ---
READY=0
for attempt in {1..120}; do
	if /usr/bin/curl -fsS "http://127.0.0.1:${PORT}/_stcore/health" > /dev/null 2>&1; then
		READY=1
		break
	fi
	if ! /bin/kill -0 "$SERVER_PID" 2>/dev/null; then
		break
	fi
	/bin/sleep 0.5
done

if [[ "$READY" != "1" ]]; then
	log "ERROR: Streamlit did not become ready"
	echo "サーバーの起動に失敗しました。ログ: $LOG_FILE" >&2
	exit 1
fi

log "GenLayer is ready at http://127.0.0.1:${PORT}"
[[ "${GENLAYER_NO_OPEN:-0}" == "1" ]] || /usr/bin/open "http://127.0.0.1:${PORT}"
exit 0
