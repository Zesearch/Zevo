"""Standalone, bounded source index reader, also executed on remote hosts."""
import csv
import json
import os
import sys


def source_identity(row):
    # Only explicit provenance fields; never infer identity from prompt content.
    for key in ('source_dataset_id', 'source_dataset', 'dataset_source', 'dataset'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.split("::", 1)[0].strip()
    for key in ('source', 'provenance'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.split("::", 1)[0].strip()
        if isinstance(value, dict):
            for field in ('dataset', 'dataset_id', 'dataset_name', 'source_dataset_id', 'source_dataset', 'name'):
                name = value.get(field)
                if isinstance(name, str) and name.strip():
                    return name.split("::", 1)[0].strip()
    return ''


def clip(value, depth=0):
    if depth > 6:
        return '…'
    if isinstance(value, str):
        return value[:4000] + ('…' if len(value) > 4000 else '')
    if isinstance(value, list):
        return [clip(v, depth+1) for v in value[:30]]
    if isinstance(value, dict):
        return {str(k)[:200]: clip(v, depth+1) for k, v in list(value.items())[:30]}
    return value


def read_source_index(path, *, max_bytes=512*1024*1024):
    counts, samples, sizes = {}, {}, {}
    total = unknown = 0
    complete = False
    try:
        suffix = os.path.splitext(path)[1].lower()
        with open(path, encoding='utf-8-sig', newline='') as stream:
            if suffix == '.json':
                if os.path.getsize(path) > min(max_bytes, 8*1024*1024):
                    return {'error': 'format_limit'}
                records = json.load(stream)
                if not isinstance(records, list):
                    return {'error': 'unreadable'}
            elif suffix == '.csv':
                csv.field_size_limit(256*1024)
                records = csv.DictReader(stream)
            elif suffix in ('.jsonl', '.ndjson'):
                def lines():
                    while True:
                        line = stream.readline(256*1024+1)
                        if not line:
                            return
                        if len(line) > 256*1024:
                            raise ValueError('oversized record')
                        if line.strip():
                            yield json.loads(line)
                records = lines()
            else:
                return {'error': 'unsupported_format'}
            scanned = 0
            for row in records:
                if not isinstance(row, dict):
                    return {'error': 'unreadable'}
                # Bound work even for CSV where text iterator tell() is unavailable.
                scanned += len(json.dumps(row, ensure_ascii=False).encode('utf-8'))
                if scanned > max_bytes:
                    break
                total += 1
                origin = source_identity(row)
                if not origin:
                    unknown += 1
                    continue
                if len(origin) > 1000 or (origin not in counts and len(counts) >= 256):
                    return {'error': 'source_limit'}
                counts[origin] = counts.get(origin, 0) + 1
                if origin not in samples:
                    if len(samples) >= 64:
                        continue
                    samples[origin], sizes[origin] = [], 0
                if len(samples[origin]) >= 100 or sizes[origin] >= 64000:
                    continue
                preview = clip(row)
                rendered = json.dumps(preview, ensure_ascii=False)
                if len(rendered) > 16000:
                    preview = {'preview': rendered[:16000] + '…'}
                sizes[origin] += len(json.dumps(preview, ensure_ascii=False).encode('utf-8'))
                samples[origin].append(preview)
            else:
                complete = True
        return {'sources': samples, 'source_counts': counts if complete else {},
                'complete': complete, 'total_rows': total, 'unknown_rows': unknown}
    except FileNotFoundError:
        return {'error': 'missing'}
    except PermissionError:
        return {'error': 'permission'}
    except (ValueError, UnicodeError, OSError, RecursionError, csv.Error):
        return {'error': 'unreadable'}


if __name__ == '__main__':
    print(json.dumps(read_source_index(sys.argv[1]), ensure_ascii=False))
