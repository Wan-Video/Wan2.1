import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request


APP_VERSION = "2.2.2"
UPDATE_REPOSITORY = "thesilent9650/Wan2.1"
UPDATE_API_URL = (
    f"https://api.github.com/repos/{UPDATE_REPOSITORY}/releases/latest"
)
UPDATE_RELEASES_URL = f"https://github.com/{UPDATE_REPOSITORY}/releases"
INSTALLER_NAME = "Wan2.1-T2V-Setup.exe"
MAX_INSTALLER_SIZE = 512 * 1024 * 1024
APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION_PATTERN = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


class UpdateError(Exception):
    pass


def _parse_version(value):
    match = VERSION_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def _latest_release():
    request = urllib.request.Request(
        UPDATE_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Wan2.1-T2V/{APP_VERSION}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read(1_000_001)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise UpdateError(f"GitHub returned HTTP {error.code}.") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise UpdateError(f"Could not reach GitHub: {error}") from error

    if len(body) > 1_000_000:
        raise UpdateError("GitHub returned an unexpectedly large release record.")
    try:
        release = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise UpdateError("GitHub returned invalid release information.") from error
    if not isinstance(release, dict):
        raise UpdateError("GitHub returned an invalid release record.")
    return release


def _release_update():
    release = _latest_release()
    if release is None:
        return None, "No app releases are published yet."

    tag = release.get("tag_name")
    latest_version = _parse_version(tag)
    current_version = _parse_version(APP_VERSION)
    if latest_version is None:
        raise UpdateError("The latest release has an invalid version tag.")
    if latest_version <= current_version:
        return None, f"Wan2.1 Text-to-Video {APP_VERSION} is up to date."

    assets = release.get("assets", [])
    if not isinstance(assets, list):
        raise UpdateError("GitHub returned an invalid release asset list.")
    asset = next(
        (
            item for item in assets
            if isinstance(item, dict) and item.get("name") == INSTALLER_NAME
        ),
        None,
    )
    if asset is None:
        return None, f"Version {tag} is available, but its setup file is missing."
    return (tag, asset), f"Version {tag} is available."


def check_for_updates():
    try:
        update, message = _release_update()
    except UpdateError as error:
        return f"Update check failed: {error}", False
    if update is None:
        return f"{message} See {UPDATE_RELEASES_URL}.", False
    return f"{message} Download and install it when you're ready.", True


def install_latest_update():
    try:
        update, message = _release_update()
        if update is None:
            return f"{message} See {UPDATE_RELEASES_URL}."
        tag, asset = update
        asset_url = asset.get("browser_download_url")
        expected_url = (
            f"https://github.com/{UPDATE_REPOSITORY}/releases/download/"
            f"{urllib.parse.quote(tag, safe='')}/{INSTALLER_NAME}"
        )
        if asset_url != expected_url:
            raise UpdateError(
                "The release setup URL is not the expected GitHub asset."
            )

        asset_size = asset.get("size")
        if type(asset_size) is not int or not 0 < asset_size <= MAX_INSTALLER_SIZE:
            raise UpdateError("The release setup file has an invalid size.")

        expected_digest = asset.get("digest")
        expected_sha256 = None
        if expected_digest is not None:
            match = (
                re.fullmatch(r"sha256:([0-9a-fA-F]{64})", expected_digest)
                if isinstance(expected_digest, str)
                else None
            )
            if match is None:
                raise UpdateError(
                    "The release setup file has an invalid SHA-256 digest."
                )
            expected_sha256 = match.group(1).lower()

        try:
            descriptor, installer_path = tempfile.mkstemp(
                prefix="Wan2.1-T2V-update-",
                suffix=".exe",
            )
        except OSError as error:
            raise UpdateError(f"Could not create an update file: {error}") from error
        os.close(descriptor)

        request = urllib.request.Request(
            asset_url,
            headers={"User-Agent": f"Wan2.1-T2V/{APP_VERSION}"},
        )
        digest = hashlib.sha256()
        downloaded = 0
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                final_url = urllib.parse.urlparse(response.geturl())
                if (
                    final_url.scheme != "https"
                    or final_url.hostname not in {
                        "github.com",
                        "objects.githubusercontent.com",
                        "release-assets.githubusercontent.com",
                    }
                ):
                    raise UpdateError("The setup download left GitHub's HTTPS hosts.")

                with open(installer_path, "wb") as installer_file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > asset_size or downloaded > MAX_INSTALLER_SIZE:
                            raise UpdateError("The downloaded setup file is too large.")
                        digest.update(chunk)
                        installer_file.write(chunk)

            if downloaded != asset_size:
                raise UpdateError("The downloaded setup file is incomplete.")
            if expected_sha256 and digest.hexdigest() != expected_sha256:
                raise UpdateError("The setup file failed its SHA-256 integrity check.")

            subprocess.Popen(
                [installer_path, f"/DIR={APP_ROOT}"],
                cwd=APP_ROOT,
            )
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            UpdateError,
        ) as error:
            try:
                os.unlink(installer_path)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                return (
                    f"Update failed: {error}. The partial download could not "
                    f"be removed: {cleanup_error}"
                )
            return f"Update failed: {error}"

        return (
            f"Version {tag} was downloaded and its installer opened. "
            "Review the setup prompts; close the app if requested."
        )
    except UpdateError as error:
        return f"Update failed: {error} See {UPDATE_RELEASES_URL}."
