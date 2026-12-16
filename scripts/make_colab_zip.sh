#!/bin/sh
# Pack the code (files tracked by git, plus new files not ignored) for Colab.
# Output: dist/maxrf-spectral-cnn.zip. Upload it to Google Drive: MyDrive/maxrf-spectral-cnn/
set -e
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/maxrf-spectral-cnn.zip
git ls-files --cached --others --exclude-standard | grep -v '^dist/' | zip -q dist/maxrf-spectral-cnn.zip -@
echo "dist/maxrf-spectral-cnn.zip: $(unzip -l dist/maxrf-spectral-cnn.zip | tail -1)"
