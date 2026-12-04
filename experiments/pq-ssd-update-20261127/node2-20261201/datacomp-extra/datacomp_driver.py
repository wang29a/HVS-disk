#!/usr/bin/env python3
"""Node2-only, resumable DataComp metadata acquisition and validation."""
import argparse
import concurrent.futures as cf
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
import zlib

ROOT = Path('/vol00/WUS4BB076D7P3E3/wangzheng/datacomp')
sys.path.insert(0, str(ROOT / 'runtime'))
import numpy as np
import pyarrow.parquet as pq
import requests

MIB = 1024 * 1024
CHUNK = 2 * MIB
FIELDS = {'b32_img': ('float16', 512), 'b32_txt': ('float16', 512),
          'dedup': ('float32', 256)}
ALL_FIELDS = dict(FIELDS, l14_img=('float16', 768), l14_txt=('float16', 768))
SLOTS = threading.BoundedSemaphore(64)
PRINT_LOCK = threading.Lock()
LOCAL = threading.local()
HOST = 'https://hf-mirror.com'


def emit(kind, **kw):
    with PRINT_LOCK:
        print(json.dumps(dict(event=kind, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                              **kw), ensure_ascii=False), flush=True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update({'Accept-Encoding': 'identity',
                                      'User-Agent': 'DataComp-metadata-audit/1.0'})
    return LOCAL.session


def safe_error(exc):
    if isinstance(exc, (ValueError, AssertionError)):
        return type(exc).__name__ + ': ' + str(exc)[:300]
    return type(exc).__name__


@contextlib.contextmanager
def response(url, start=None, end=None, redirects=True):
    headers = {} if start is None else {'Range': f'bytes={start}-{end}'}
    with SLOTS:
        with session().get(url, headers=headers, stream=True, allow_redirects=redirects,
                           timeout=(15, 30)) as r:
            if start is None:
                if r.status_code != 200:
                    raise ValueError(f'HTTP status {r.status_code}')
            else:
                expected = f'bytes {start}-{end}/'
                if r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(expected):
                    raise ValueError(f'Invalid HTTP range response: {r.status_code}, '
                                     f'{r.headers.get("Content-Range")}')
            yield r


def get_json(url):
    last = None
    for attempt in range(4):
        try:
            with response(url) as r:
                body = r.json()
                following = r.links.get('next', {}).get('url')
            if following:
                parts = urllib.parse.urlsplit(following)
                following = HOST + parts.path + ('?' + parts.query if parts.query else '')
            return body, following
        except Exception as exc:
            last = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise ValueError('Metadata API failed after initial attempt plus 3 retries: ' + safe_error(last))


def catalogue(scale):
    destination = ROOT / scale / 'catalogue.json'
    if destination.exists():
        return json.loads(destination.read_text())
    repo = 'mlfoundations/datacomp_' + scale
    info, _ = get_json(HOST + '/api/datasets/' + repo)
    revision = info['sha']
    url = HOST + f'/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000'
    entries = []
    while url:
        page, url = get_json(url)
        entries.extend(x for x in page if x['type'] == 'file' and
                       x['path'].endswith(('.npz', '.parquet')))
    shards = {}
    for entry in entries:
        key, extension = entry['path'].rsplit('.', 1)
        sha = entry.get('lfs', {}).get('oid')
        if not sha or len(sha) != 64:
            raise ValueError('Missing official LFS SHA-256: ' + entry['path'])
        shards.setdefault(key, {})[extension] = dict(path=entry['path'], size=entry['size'], sha256=sha)
    if not shards or any(set(pair) != {'npz', 'parquet'} for pair in shards.values()):
        raise ValueError('NPZ/Parquet shard pairing is incomplete')
    result = dict(repo=repo, revision=revision, transport_host=HOST,
                  official_source='https://huggingface.co/datasets/' + repo,
                  shards=shards, full_npz_bytes=sum(x['npz']['size'] for x in shards.values()),
                  parquet_bytes=sum(x['parquet']['size'] for x in shards.values()))
    atomic_json(destination, result)
    emit('CATALOGUE', scale=scale, revision=revision, shards=len(shards),
         full_npz_bytes=result['full_npz_bytes'], parquet_bytes=result['parquet_bytes'])
    return result


def source_url(cat, entry, official=False):
    host = 'https://huggingface.co' if official else HOST
    return host + f'/datasets/{cat["repo"]}/resolve/{cat["revision"]}/' + entry['path'] + '?download=true'


def resolve(url):
    with response(url, 0, 0) as r:
        return r.url


def range_bytes(url, start, length):
    if length <= 0:
        raise ValueError('Nonpositive byte range')
    with response(url, start, start + length - 1) as r:
        body = r.content
    if len(body) != length:
        raise ValueError('Short range read')
    return body


def hashes(path):
    sha = hashlib.sha256()
    crc = 0
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(4 * MIB), b''):
            sha.update(data)
            crc = zlib.crc32(data, crc)
    return sha.hexdigest(), crc & 0xffffffff


def transfer(url, source_start, length, dest):
    """Persist completed and partial HTTP chunks, then atomically assemble."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts = dest.with_name(dest.name + '.parts')
    parts.mkdir(exist_ok=True)
    chunks = [(i, off, min(CHUNK, length - off)) for i, off in enumerate(range(0, length, CHUNK))]

    def one(item):
        i, relative, count = item
        part = parts / f'{i:08d}'
        have = part.stat().st_size if part.exists() else 0
        if have > count:
            part.unlink()
            have = 0
        if have == count:
            return count
        begin = source_start + relative + have
        finish = source_start + relative + count - 1
        started = time.monotonic()
        with response(url, begin, finish) as r:
            with part.open('ab') as f:
                for block in r.iter_content(65536):
                    if block:
                        f.write(block)
                    if time.monotonic() - started > 120:
                        raise ValueError('Chunk exceeded 120-second budget; resume retained bytes')
        if part.stat().st_size != count:
            raise ValueError('Chunk length mismatch')
        return count

    errors = []
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(one, chunk) for chunk in chunks]
        for future in cf.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(safe_error(exc))
    if errors:
        raise ValueError(f'{len(errors)} HTTP chunks incomplete: {errors[0]}')
    assembly = dest.with_name(dest.name + '.assembling')
    with assembly.open('wb') as out:
        for i, _, count in chunks:
            with (parts / f'{i:08d}').open('rb') as src:
                shutil.copyfileobj(src, out, MIB)
    if assembly.stat().st_size != length:
        raise ValueError('Assembled file length mismatch')
    assembly.replace(dest)
    return parts


def full_file(cat, entry, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size == entry['size']:
        sha, _ = hashes(dest)
        if sha == entry['sha256']:
            return dict(path=str(dest), bytes=entry['size'], sha256=sha, official_sha256_verified=True)
        dest.unlink()
        shutil.rmtree(dest.with_name(dest.name + '.parts'), ignore_errors=True)
    url = resolve(source_url(cat, entry))
    parts = transfer(url, 0, entry['size'], dest)
    sha, _ = hashes(dest)
    if sha != entry['sha256']:
        dest.unlink()
        shutil.rmtree(parts, ignore_errors=True)
        raise ValueError('Official SHA-256 mismatch: ' + entry['path'])
    shutil.rmtree(parts)
    return dict(path=str(dest), bytes=entry['size'], sha256=sha, official_sha256_verified=True)


def decode_npy_header(f):
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
    elif version == (2, 0):
        shape, order, dtype = np.lib.format.read_array_header_2_0(f)
    else:
        raise ValueError('Unsupported NPY version: ' + repr(version))
    if dtype.hasobject:
        raise ValueError('Object array rejected')
    return dict(shape=list(shape), dtype=str(dtype), dtype_descr=dtype.str,
                fortran_order=order, header_bytes=f.tell())


def validate_arrays(arrays, expected, rows):
    if set(arrays) != set(expected):
        raise ValueError('Unexpected array fields: ' + repr(sorted(arrays)))
    for field, (dtype, dim) in expected.items():
        info = arrays[field]
        if info['shape'] != [rows, dim] or info['dtype'] != dtype:
            raise ValueError('Shape/dtype mismatch: ' + field + ' ' + repr(info))


def small_shard(cat, shard, entries, previous=None):
    dest = ROOT / 'small' / 'data'
    records = {ext: full_file(cat, entries[ext], dest / entries[ext]['path'])
               for ext in ('parquet', 'npz')}
    rows = pq.ParquetFile(records['parquet']['path']).metadata.num_rows
    arrays = {}
    with zipfile.ZipFile(records['npz']['path']) as archive:
        for member in archive.infolist():
            if not member.filename.endswith('.npy'):
                raise ValueError('Unexpected NPZ member')
            with archive.open(member) as f:
                info = decode_npy_header(f)
            arrays[member.filename[:-4]] = info
            payload = math.prod(info['shape']) * np.dtype(info['dtype_descr']).itemsize
            if info['header_bytes'] + payload != member.file_size:
                raise ValueError('NPY byte count mismatch')
    validate_arrays(arrays, ALL_FIELDS, rows)
    return dict(scale='small', shard=shard, rows=rows, files=records, arrays=arrays,
                repository=cat['repo'], revision=cat['revision'], row_counts_match=True)


def zip_directory(url, size):
    """Read EOCD / ZIP64 metadata and the exact central directory only."""
    if size < 22:
        raise ValueError('ZIP archive too short')
    tail_start = size - 22
    tail = range_bytes(url, tail_start, size - tail_start)
    if not tail.startswith(b'PK\x05\x06'):
        tail_start = max(0, size - (65535 + 22 + 20))
        tail = range_bytes(url, tail_start, size - tail_start)
    pos = tail.rfind(b'PK\x05\x06')
    if pos < 0 or pos + 22 > len(tail):
        raise ValueError('ZIP end-of-central-directory missing')
    end = struct.unpack_from('<4s4H2LH', tail, pos)
    if pos + 22 + end[7] != len(tail) or end[1] != 0 or end[2] != 0:
        raise ValueError('Invalid or multidisk ZIP')
    count, cd_length, cd_start = end[4], end[5], end[6]
    if count == 65535 or cd_length == 0xffffffff or cd_start == 0xffffffff:
        locator_start = tail_start + pos - 20
        loc = range_bytes(url, locator_start, 20)
        sig, disk, zip64_start, disks = struct.unpack('<4sLQL', loc)
        if sig != b'PK\x06\x07' or disk != 0 or disks != 1:
            raise ValueError('Invalid ZIP64 locator')
        z64 = struct.unpack('<4sQ2H2L4Q', range_bytes(url, zip64_start, 56))
        if z64[0] != b'PK\x06\x06' or z64[4] or z64[5]:
            raise ValueError('Invalid ZIP64 end record')
        count, cd_length, cd_start = z64[7], z64[8], z64[9]
    if cd_start + cd_length > size or cd_length > 16 * MIB:
        raise ValueError('Invalid central directory bounds')
    body = range_bytes(url, cd_start, cd_length)
    members = {}
    offset = 0
    while offset < len(body):
        h = struct.unpack_from('<4s6H3L5H2L', body, offset)
        if h[0] != b'PK\x01\x02':
            raise ValueError('Invalid central directory entry')
        name_len, extra_len, comment_len = h[10:13]
        name = body[offset + 46:offset + 46 + name_len].decode('utf-8' if h[3] & 0x800 else 'cp437')
        extra = body[offset + 46 + name_len:offset + 46 + name_len + extra_len]
        compressed, uncompressed, local_offset = h[8], h[9], h[16]
        ep = 0
        while ep + 4 <= len(extra):
            tag, length = struct.unpack_from('<HH', extra, ep)
            data = extra[ep + 4:ep + 4 + length]
            if tag == 1:
                zp = 0
                values = [uncompressed, compressed, local_offset]
                for i in range(3):
                    if values[i] == 0xffffffff:
                        values[i] = struct.unpack_from('<Q', data, zp)[0]
                        zp += 8
                uncompressed, compressed, local_offset = values
            ep += 4 + length
        if name in members:
            raise ValueError('Duplicate ZIP member')
        members[name] = dict(name=name, flags=h[3], compression=h[4], crc32=h[7],
                             compressed_bytes=compressed, uncompressed_bytes=uncompressed,
                             local_header_offset=local_offset)
        offset += 46 + name_len + extra_len + comment_len
    if len(members) != count or offset != len(body):
        raise ValueError('ZIP central directory entry count mismatch')
    return members, dict(offset=cd_start, length=cd_length, entries=count)


def member_plan(url, directory_start, member):
    if member['compression'] != 0 or member['flags'] & 1:
        raise ValueError('Selected member must be unencrypted ZIP_STORED')
    local = struct.unpack('<4s5H3L2H', range_bytes(url, member['local_header_offset'], 30))
    if local[0] != b'PK\x03\x04' or local[3] != 0 or local[2] & 1:
        raise ValueError('Invalid ZIP local header')
    name_length, extra_length = local[9:11]
    name = range_bytes(url, member['local_header_offset'] + 30, name_length)
    if name.decode('utf-8' if local[2] & 0x800 else 'cp437') != member['name']:
        raise ValueError('Local/central ZIP filename mismatch')
    start = member['local_header_offset'] + 30 + name_length + extra_length
    length = member['compressed_bytes']
    if length != member['uncompressed_bytes'] or start + length > directory_start:
        raise ValueError('Invalid member data bounds')
    return dict(member, payload_offset=start, payload_length=length)


def selected_member(url, expected, dest):
    start, length = expected['payload_offset'], expected['payload_length']
    member = expected
    if dest.exists() and dest.stat().st_size == length:
        sha, crc = hashes(dest)
        if crc == member['crc32']:
            return sha, crc, expected
        dest.unlink()
        shutil.rmtree(dest.with_name(dest.name + '.parts'), ignore_errors=True)
    parts = transfer(url, start, length, dest)
    sha, crc = hashes(dest)
    if crc != member['crc32']:
        dest.unlink()
        shutil.rmtree(parts, ignore_errors=True)
        raise ValueError('Selected member ZIP CRC32 mismatch')
    shutil.rmtree(parts)
    return sha, crc, expected


def medium_shard(cat, shard, entries, previous=None):
    dest = ROOT / 'medium' / 'data' / shard
    dest.mkdir(parents=True, exist_ok=True)
    parquet = full_file(cat, entries['parquet'], dest / Path(entries['parquet']['path']).name)
    rows = pq.ParquetFile(parquet['path']).metadata.num_rows
    url = resolve(source_url(cat, entries['npz']))
    members, directory = zip_directory(url, entries['npz']['size'])
    required = [field + '.npy' for field in FIELDS]
    if any(name not in members for name in required):
        raise ValueError('Requested NPZ field missing')
    plans = {field: member_plan(url, directory['offset'], members[field + '.npy']) for field in FIELDS}
    headers = {}
    for field, plan in plans.items():
        headers[field] = decode_npy_header(io.BytesIO(range_bytes(url, plan['payload_offset'],
                                                    min(4096, plan['payload_length']))))
        payload_bytes = math.prod(headers[field]['shape']) * np.dtype(headers[field]['dtype_descr']).itemsize
        if headers[field]['header_bytes'] + payload_bytes != plan['payload_length']:
            raise ValueError('Remote NPY header/length mismatch: ' + field)
    validate_arrays(headers, FIELDS, rows)
    atomic_json(dest / 'zip_directory.json', dict(repository=cat['repo'], revision=cat['revision'],
                source_shard=entries['npz']['path'], official_npz_sha256=entries['npz']['sha256'],
                whole_npz_sha256_verified=False, directory=directory, members=members,
                selected_field_plans=plans, selected_field_headers=headers))
    arrays = {}
    fields = {}
    for field, (dtype, dim) in FIELDS.items():
        path = dest / (field + '.npy')
        sha, crc, metadata = selected_member(url, plans[field], path)
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        info = dict(shape=list(arr.shape), dtype=str(arr.dtype), dtype_descr=arr.dtype.str)
        del arr
        arrays[field] = info
        source = dict(repository=cat['repo'], revision=cat['revision'], source_shard=entries['npz']['path'],
                      official_source_url=source_url(cat, entries['npz'], official=True),
                      transport_host=HOST, official_npz_sha256=entries['npz']['sha256'],
                      whole_npz_sha256_verified=False, downloaded_member_crc32_verified=True,
                      local_sha256=sha, local_crc32=f'{crc:08x}', local_path=str(path),
                      **metadata, **info)
        source['http_ranges'] = [dict(source_offset=metadata['payload_offset'] + offset,
                                     length=min(CHUNK, metadata['payload_length'] - offset),
                                     local_offset=offset)
                                 for offset in range(0, metadata['payload_length'], CHUNK)]
        atomic_json(path.with_name(path.name + '.source.json'), source)
        fields[field] = dict(path=str(path), bytes=path.stat().st_size, sha256=sha,
                             crc32=f'{crc:08x}', source_manifest=str(path) + '.source.json', **info,
                             source_offset=metadata['payload_offset'], source_length=metadata['payload_length'])
    validate_arrays(arrays, FIELDS, rows)
    return dict(scale='medium', shard=shard, rows=rows, parquet=parquet, fields=fields,
                repository=cat['repo'], revision=cat['revision'], row_counts_match=True,
                full_npz_downloaded=False, whole_npz_sha256_verified=False)


def record_path(scale, shard):
    return ROOT / scale / 'records' / (shard.replace('/', '__') + '.json')


def run_shard(scale, cat, shard, entries):
    record = record_path(scale, shard)
    if record.exists():
        existing = json.loads(record.read_text())
        if existing['status'] == 'ok':
            result = existing['result']
            files = list(result.get('files', {}).values())
            files += [result['parquet']] if 'parquet' in result else []
            files += list(result.get('fields', {}).values())
            if all(Path(x['path']).exists() and Path(x['path']).stat().st_size == x['bytes'] for x in files):
                return existing
        if existing['status'] == 'failed' and existing.get('attempts', 0) >= 4:
            return existing
    previous = json.loads(record.read_text()) if record.exists() else {}
    attempts = previous.get('attempts', 0)
    history = previous.get('errors', [])
    started = time.time()
    for attempt in range(attempts + 1, 5):
        atomic_json(record, dict(status='running', scale=scale, attempts=attempt - 1, errors=history, shard=shard))
        emit('SHARD_START', scale=scale, shard=shard, attempt=attempt)
        try:
            result = (small_shard if scale == 'small' else medium_shard)(cat, shard, entries)
            outcome = dict(status='ok', scale=scale, attempts=attempt, shard=shard, elapsed_seconds=time.time() - started,
                           errors=history, result=result)
            atomic_json(record, outcome)
            emit('SHARD_OK', scale=scale, shard=shard, rows=result['rows'], attempt=attempt)
            return outcome
        except Exception as exc:
            error = dict(attempt=attempt, error=safe_error(exc), time_unix=time.time())
            history.append(error)
            outcome = dict(status='failed' if attempt == 4 else 'retrying', scale=scale, attempts=attempt,
                           shard=shard, errors=history)
            atomic_json(record, outcome)
            emit('SHARD_RETRY' if attempt < 4 else 'SHARD_FAILED', scale=scale, shard=shard,
                 attempt=attempt, error=error['error'])
            if attempt < 4:
                time.sleep(min(30, 2 ** attempt))
    return outcome


def rebuild_manifest(scale):
    records = []
    for path in sorted((ROOT / scale / 'records').glob('*.json')):
        with path.open() as f:
            records.append(json.load(f))
    dest = ROOT / scale / 'manifest.jsonl'
    with dest.with_suffix('.jsonl.tmp').open('w') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    dest.with_suffix('.jsonl.tmp').replace(dest)
    csv_path = ROOT / scale / 'manifest.csv'
    with csv_path.with_suffix('.csv.tmp').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['shard', 'status', 'rows', 'file_or_field', 'sha256', 'official_sha256_verified',
                         'source_offset', 'source_length', 'attempts'])
        for record in records:
            if record['status'] != 'ok':
                writer.writerow([record['shard'], record['status'], '', '', '', '', '', '', record['attempts']])
                continue
            result = record['result']
            files = result.get('files') or dict(parquet=result['parquet'], **result['fields'])
            for name, info in files.items():
                writer.writerow([record['shard'], 'ok', result['rows'], name, info['sha256'],
                                 info.get('official_sha256_verified', False), info.get('source_offset', ''),
                                 info.get('source_length', ''), record['attempts']])
    csv_path.with_suffix('.csv.tmp').replace(csv_path)
    successful = [r for r in records if r['status'] == 'ok']
    failures = [r for r in records if r['status'] == 'failed']
    result = dict(scale=scale, successful_shards=len(successful), failed_shards=len(failures),
                  rows=sum(r['result']['rows'] for r in successful),
                  bytes=sum(sum(x['bytes'] for x in r['result']['files'].values()) if scale == 'small'
                            else r['result']['parquet']['bytes'] + sum(x['bytes'] for x in r['result']['fields'].values())
                            for r in successful), failures=failures, manifest=str(dest), csv=str(csv_path))
    atomic_json(ROOT / scale / 'summary.json', result)
    return result


def seed_probe(cat):
    origin = Path.home() / 'datacomp-commonpool-probe'
    for pair in cat['shards'].values():
        for entry in pair.values():
            src = origin / Path(entry['path']).name
            target = ROOT / 'small' / 'data' / entry['path']
            if src.exists() and not target.exists() and src.stat().st_size == entry['size']:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                emit('SEED_COPIED_ON_NODE2', path=entry['path'])


def phase(scale, cat):
    began = time.time()
    items = sorted(cat['shards'].items())
    # Reuse the already downloaded small probe; otherwise sort by source size.
    if scale == 'small':
        seed_probe(cat)
        items.sort(key=lambda x: x[1]['npz']['size'])
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_shard, scale, cat, shard, entries) for shard, entries in items]
        for future in cf.as_completed(futures):
            future.result()
            summary = rebuild_manifest(scale)
            emit('PHASE_PROGRESS', scale=scale, completed=summary['successful_shards'],
                 failed=summary['failed_shards'], total=len(items), rows=summary['rows'])
    result = rebuild_manifest(scale)
    result['elapsed_seconds_this_run'] = time.time() - began
    result['catalogue_shards'] = len(items)
    atomic_json(ROOT / scale / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--small-only', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    initial = ROOT / 'run.json'
    if not initial.exists():
        atomic_json(initial, dict(started_unix=time.time(), root=str(ROOT), machine='node2',
                                 initial_free_bytes=shutil.disk_usage(ROOT).free,
                                 step2_allowed=shutil.disk_usage(ROOT).free >= 600_000_000_000,
                                 retry_policy='initial attempt + 3 retries per shard',
                                 images=False, node3_transfers=False))
    run = json.loads(initial.read_text())
    cat = catalogue('small')
    atomic_json(ROOT / 'status.json', dict(state='small_running', run=run))
    small = phase('small', cat)
    if args.small_only or not run['step2_allowed'] or shutil.disk_usage(ROOT).free < 600_000_000_000:
        final = dict(state='small_only_complete_with_failures' if small['failed_shards'] else 'small_only_complete',
                     small=small, reason='600 GB gate or explicit small-only')
    else:
        atomic_json(ROOT / 'status.json', dict(state='medium_running', small=small, run=run))
        medium = phase('medium', catalogue('medium'))
        final = dict(state='complete' if not medium['failed_shards'] and not small['failed_shards'] else 'complete_with_failures',
                     small=small, medium=medium)
    final.update(elapsed_seconds=time.time() - run['started_unix'], ended_unix=time.time(),
                 disk_free_bytes=shutil.disk_usage(ROOT).free, root=str(ROOT))
    final['allocated_bytes'] = int(subprocess.check_output(['du', '-s', '-B1', str(ROOT)], text=True).split()[0])
    failures = list(small.get('failures', []))
    if 'medium' in final:
        failures += final['medium']['failures']
    atomic_json(ROOT / 'failures.json', failures)
    final['failure_count'] = len(failures)
    atomic_json(ROOT / 'status.json', final)
    emit('RUN_FINISHED', **final)


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / '.download.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        emit('ALREADY_RUNNING')
        raise SystemExit(2)
    try:
        main()
    except Exception as exc:
        emit('RUN_FATAL', error=safe_error(exc))
        atomic_json(ROOT / 'fatal.json', dict(error=safe_error(exc), time_unix=time.time()))
        raise SystemExit(1)
