# Manty Creator Studio — build, test and install.
#   make install      embedded-engine app -> "/Applications/Manty Creator Studio.app"
#   make help         all targets
APP_NAME    := Manty Creator Studio.app
BUILD_APP   := app/build/$(APP_NAME)
INSTALL_DIR ?= /Applications
CKPT_DIR    := $(HOME)/.cache/mantyblur/checkpoints

.DEFAULT_GOAL := help
.PHONY: help engine app package install uninstall guard-install run icon test test-engine test-app check clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

engine:  ## Set up the Python engine venv (engine/.venv)
	cd engine && SAM2_BUILD_CUDA=0 uv sync

app: engine  ## Dev app linked to this checkout's engine/ -> app/build/
	app/scripts/build_app.sh

package: engine  ## Self-contained app with the engine embedded (~1 GB) -> app/build/
	app/scripts/build_app.sh --embed

install: guard-install check package  ## Package and install to /Applications (INSTALL_DIR=...; replaces an existing copy)
	@if pgrep -qf "$(INSTALL_DIR)/$(APP_NAME)/Contents/"; then \
	  echo "$(INSTALL_DIR)/$(APP_NAME) is running — quit it first" >&2; exit 1; fi
	rm -rf "$(INSTALL_DIR)/$(APP_NAME)"
	ditto "$(BUILD_APP)" "$(INSTALL_DIR)/$(APP_NAME)"
	@echo "installed: $(INSTALL_DIR)/$(APP_NAME)"

uninstall: guard-install  ## Remove the installed app (keeps models and projects)
	@if pgrep -qf "$(INSTALL_DIR)/$(APP_NAME)/Contents/"; then \
	  echo "$(INSTALL_DIR)/$(APP_NAME) is running — quit it first" >&2; exit 1; fi
	rm -rf "$(INSTALL_DIR)/$(APP_NAME)"

guard-install:
	@test -n "$(INSTALL_DIR)" || { echo "INSTALL_DIR is empty" >&2; exit 1; }

run:  ## Open the installed app
	open "$(INSTALL_DIR)/$(APP_NAME)"

icon:  ## Regenerate app/Resources/AppIcon.icns
	app/scripts/make-icon.sh

check:  ## Warn about runtime requirements that are not bundled
	@command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null \
	  || echo "warning: ffmpeg/ffprobe not found (brew install ffmpeg) — the app needs them"
	@ls $(CKPT_DIR)/sam2.1_hiera_*.pt >/dev/null 2>&1 \
	  || echo "warning: no SAM 2.1 checkpoint in $(CKPT_DIR) — see README"
	@test ! -d "$(INSTALL_DIR)/MantyBlur.app" \
	  || echo "note: old $(INSTALL_DIR)/MantyBlur.app (before the rename) is still installed — remove it if unused"
	@test -f $(CKPT_DIR)/bandit_plus_dnr_sdr_11.47.chpt \
	  || echo "note: BandIt checkpoint missing in $(CKPT_DIR) — audio separation disabled until downloaded (see README)"

test: test-engine test-app  ## Run engine and app tests

test-engine:  ## Engine tests (pytest)
	cd engine && uv run pytest -q

test-app:  ## App unit + integration tests (swift test)
	cd app && swift test

clean:  ## Remove build outputs (not the venv, models or projects)
	rm -rf app/build app/.build
