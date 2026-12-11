"""
Hugging Face dataset access without downloading archives.

"""
import gzip
import hashlib
import io
import json
import os
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
RETRIES = 6
# A dropped connection mid-archive surfaces as any of these.
STREAM_ERRORS = (OSError, EOFError, tarfile.TarError, zlib.error)


def _token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    home = Path(os.environ.get("HF_HOME", Path.home()/".cache"/"huggingface"))
    path = home/"token"
    return path.read_text().strip() if path.exists() else None


def _request(url, headers=None, method="GET"):
    headers = dict(headers or {})
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers, method=method)


def _open(url, headers=None, method="GET", timeout=120):
    """urlopen with exponential backoff on network errors, 429 and 5xx."""
    for attempt in range(RETRIES):
        try:
            return urllib.request.urlopen(_request(url, headers, method), timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429) and error.code < 500 or attempt == RETRIES-1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == RETRIES-1:
                raise
        time.sleep(min(60, 2**attempt))


def resolve_revision(repo, revision="main"):
    """Commit sha for a dataset revision; manifests pin it for reproducibility."""
    with _open(f"{ENDPOINT}/api/datasets/{repo}/revision/{urllib.parse.quote(revision, safe='')}") as response:
        return json.load(response)["sha"]


def list_files(repo, revision, folder=""):
    url = f"{ENDPOINT}/api/datasets/{repo}/tree/{revision}/{urllib.parse.quote(folder)}"
    with _open(url) as response:
        return [entry for entry in json.load(response) if entry["type"] == "file"]


def file_url(repo, revision, path):
    return f"{ENDPOINT}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def download(repo, revision, path, destination):
    """Fetch a (small) annotation file once; atomic so concurrent jobs do not race."""
    destination = Path(destination)
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".{os.getpid()}.part")
    with _open(file_url(repo, revision, path), timeout=600) as response, temporary.open("wb") as out:
        while chunk := response.read(1 << 22):
            out.write(chunk)
    temporary.replace(destination)
    return destination


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (for zipfile)."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        with _open(url, method="HEAD") as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (offset if whence == 0 else self.position + offset if whence == 1
                         else self.size + offset)
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        data = read_range(self.url, self.position, min(len(buffer), self.size - self.position))
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def read_range(url, offset, length):
    with _open(url, {"Range": f"bytes={offset}-{offset+length-1}"}) as response:
        data = response.read()
    if len(data) != length:
        raise IOError(f"Short range read from {url}: {len(data)} != {length}")
    return data


def _cache_name(*parts):
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()


class ZipArchive:
    """Random member access to a remote zip; the central directory is parsed once."""

    def __init__(self, url, index_dir):
        self.url = url
        path = Path(index_dir)/f"{_cache_name(url)}.json.gz"
        if path.exists():
            self.entries = json.loads(gzip.decompress(path.read_bytes()))
        else:
            with zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20)) as archive:
                self.entries = {info.filename: [info.header_offset, info.compress_size, info.compress_type,
                                                info.file_size]
                                for info in archive.infolist() if not info.is_dir()}
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.part")
            temporary.write_bytes(gzip.compress(json.dumps(self.entries).encode()))
            temporary.replace(path)
        self._by_basename = None

    def lookup(self, member):
        """Exact name, else a unique basename match (zip layouts differ from annotations)."""
        if member in self.entries:
            return member
        if self._by_basename is None:
            self._by_basename = {}
            for name in self.entries:
                self._by_basename.setdefault(os.path.basename(name), []).append(name)
        matches = self._by_basename.get(os.path.basename(member), [])
        if len(matches) != 1:
            raise KeyError(f"{member}: {len(matches)} matches in {self.url}")
        return matches[0]

    def read(self, member):
        offset, compressed, method, size = self.entries[self.lookup(member)]
        header = read_range(self.url, offset, 30)
        if header[:4] != b"PK\x03\x04":
            raise IOError(f"Bad local header for {member}")
        name_length = int.from_bytes(header[26:28], "little")
        extra_length = int.from_bytes(header[28:30], "little")
        data = read_range(self.url, offset + 30 + name_length + extra_length, compressed)
        if method == zipfile.ZIP_STORED:
            pass
        elif method == zipfile.ZIP_DEFLATED:
            data = zlib.decompressobj(-15).decompress(data)
        else:
            raise NotImplementedError(f"Zip compression {method}")
        if len(data) != size:
            raise IOError(f"Size mismatch for {member}")
        return data


def stream_tar(url, select):
    """Yield (member_name, bytes) for members where select(name) is true.

    The generator reads the gzip stream in order; the caller may stop early (closing
    the connection), which is how quota-limited sampling avoids full downloads.
    Network failures propagate; callers restart and skip what they already cached.
    """
    with _open(url, timeout=600) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and select(member.name):
                    yield member.name, archive.extractfile(member).read()
