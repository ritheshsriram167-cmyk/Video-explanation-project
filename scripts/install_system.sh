#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

echo "[install_system] Updating apt package index..."
apt-get update -qq

echo "[install_system] Installing ManimCE, minimal LaTeX (dvisvgm), FFmpeg, TTS, and build tools..."
apt-get install -y --no-install-recommends \
  ffmpeg \
  libcairo2-dev \
  libpango1.0-dev \
  pkg-config \
  dvisvgm \
  texlive \
  texlive-latex-base \
  texlive-fonts-recommended \
  texlive-latex-extra \
  texlive-science \
  tipa \
  espeak-ng \
  build-essential \
  cmake \
  git \
  curl \
  ca-certificates

apt-get clean
rm -rf /var/lib/apt/lists/*
echo "[install_system] System dependencies installed."
